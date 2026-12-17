import json
import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import milp, LinearConstraint, Bounds
from xgboost import XGBRegressor

st.set_page_config(page_title="FPL Ultimate Suite", layout="wide")


def check_password():
    expected_pw = None
    try:
        if "APP_PASSWORD" in st.secrets:
            expected_pw = str(st.secrets["APP_PASSWORD"])
    except Exception:
        expected_pw = None

    if not expected_pw:
        return True

    if st.session_state.get("auth_ok", False):
        return True

    st.title("เข้าสู่ระบบผู้ช่วยจัดตัว FPL")
    st.caption("กรุณากรอกรหัสผ่านเพื่อเข้าใช้งาน")
    pw_input = st.text_input("รหัสผ่าน", type="password")
    if st.button("เข้าสู่ระบบ"):
        if pw_input == expected_pw:
            st.session_state["auth_ok"] = True
            st.rerun()
        else:
            st.error("รหัสผ่านไม่ถูกต้องครับ")
    return False


if not check_password():
    st.stop()

BASE_URL = "https://fantasy.premierleague.com/api/"
POS_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
POS_TH = {"GK": "โกล", "DEF": "กองหลัง", "MID": "กองกลาง", "FWD": "กองหน้า"}
FORMATION_LIMITS = {
    "GK": (1, 1),
    "DEF": (3, 5),
    "MID": (2, 5),
    "FWD": (1, 3),
}


def compute_selling_price(purchase_cost: float, current_cost: float) -> float:
    p_tenths = int(round(purchase_cost * 10))
    c_tenths = int(round(current_cost * 10))
    if c_tenths <= p_tenths:
        return round(c_tenths / 10.0, 1)
    gain_tenths = (c_tenths - p_tenths) // 2
    return round((p_tenths + gain_tenths) / 10.0, 1)


def fdr_label(fdr_val: float) -> str:
    if fdr_val <= 2.2:
        return f"ง่าย ({fdr_val:.1f})"
    if fdr_val <= 3.3:
        return f"กลางๆ ({fdr_val:.1f})"
    return f"ยาก ({fdr_val:.1f})"


@st.cache_data(ttl=600)
def fetch_fpl_core():
    boot = requests.get(f"{BASE_URL}bootstrap-static/", timeout=30).json()
    fixtures = requests.get(f"{BASE_URL}fixtures/", timeout=30).json()
    total_players_approx = max(float(boot.get("total_players", 10_000_000)), 1_000_000.0)

    teams_df = pd.DataFrame(boot["teams"])
    team_short = dict(zip(teams_df["id"], teams_df["short_name"]))

    events_df = pd.DataFrame(boot["events"])
    finished_gws = sorted(events_df[events_df["finished"]]["id"].astype(int).tolist())
    upcoming = events_df[~events_df["finished"]]
    next_gw = int(upcoming.iloc[0]["id"]) if not upcoming.empty else int(events_df.iloc[-1]["id"])
    max_gw = int(events_df["id"].max())

    df = pd.DataFrame(boot["elements"])
    df["team_name"] = df["team"].map(team_short)
    df["pos"] = df["element_type"].map(POS_MAP)
    df["pos_th"] = df["pos"].map(POS_TH)
    df["cost"] = df["now_cost"] / 10.0
    df["ep_next_num"] = pd.to_numeric(df["ep_next"], errors="coerce").fillna(0.0)
    df["form_num"] = pd.to_numeric(df["form"], errors="coerce").fillna(0.0)
    df["ppg_num"] = pd.to_numeric(df["points_per_game"], errors="coerce").fillna(0.0)
    df["ownership"] = pd.to_numeric(df["selected_by_percent"], errors="coerce").fillna(0.0)
    df["chance"] = pd.to_numeric(df["chance_of_playing_next_round"], errors="coerce").fillna(100.0) / 100.0
    df["minutes_num"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0.0)

    tr_in = pd.to_numeric(df.get("transfers_in_event", 0), errors="coerce").fillna(0.0)
    tr_out = pd.to_numeric(df.get("transfers_out_event", 0), errors="coerce").fillna(0.0)
    df["net_transfers"] = tr_in - tr_out
    est_owners = np.maximum((df["ownership"] / 100.0) * total_players_approx, 50_000.0)
    df["price_pressure_idx"] = np.round((df["net_transfers"] / est_owners) * 100.0, 2)

    def price_trend_th(val: float) -> str:
        if val >= 12.0:
            return "ลุ้นขึ้นราคาเร็ว"
        if val >= 5.0:
            return "มีแรงซื้อหนุน"
        if val <= -12.0:
            return "เสี่ยงลงราคาเร็ว"
        if val <= -5.0:
            return "มีแรงขายกดดัน"
        return "ทรงตัว"

    df["price_trend_th"] = df["price_pressure_idx"].map(price_trend_th)

    def status_text(row):
        ch = row["chance"]
        if row["status"] == "i" or ch == 0:
            return "บาดเจ็บ/ลงไม่ได้"
        if ch < 0.75:
            return f"ลุ้นลง ({int(ch * 100)}%)"
        return "พร้อมลง"

    df["fitness_th"] = df.apply(status_text, axis=1)
    return df, fixtures, team_short, next_gw, max_gw, finished_gws


def build_multi_gw_fixture_map(fixtures: list, team_short: dict, start_gw: int, horizon: int, max_gw: int):
    end_gw = min(max_gw, start_gw + horizon - 1)
    target_gws = list(range(start_gw, end_gw + 1))
    summary_map = {}

    for tid in team_short:
        per_gw_details = []
        fdr_factors_sum = 0.0
        total_matches = 0
        next_fdrs = []
        next_opps = []
        gw2_fdrs = []
        gw2_count = 0

        for gw in target_gws:
            gw_m = [f for f in fixtures if f.get("event") == gw and (f.get("team_h") == tid or f.get("team_a") == tid)]
            if not gw_m:
                per_gw_details.append(f"GW{gw}: ไม่มีแข่ง")
                continue

            total_matches += len(gw_m)
            gw_labels = []
            for m in gw_m:
                if m.get("team_h") == tid:
                    opp = team_short.get(m.get("team_a"), m.get("team_a"))
                    fdr = float(m.get("team_h_difficulty", 3))
                    gw_labels.append(f"{opp} (เหย้า)")
                else:
                    opp = team_short.get(m.get("team_h"), m.get("team_h"))
                    fdr = float(m.get("team_a_difficulty", 3))
                    gw_labels.append(f"{opp} (เยือน)")

                fdr_factors_sum += float(np.clip(1.0 + (3.0 - fdr) * 0.12, 0.65, 1.40))
                if gw == start_gw:
                    next_fdrs.append(fdr)
                    next_opps.append(gw_labels[-1])
                elif gw == start_gw + 1:
                    gw2_fdrs.append(fdr)
                    gw2_count += 1

            per_gw_details.append(f"GW{gw}: " + ", ".join(gw_labels))

        summary_map[tid] = {
            "next_fdr": float(np.mean(next_fdrs)) if next_fdrs else 3.0,
            "next_opp": ", ".join(next_opps) if next_opps else "ไม่มีแข่งนัดนี้",
            "next_gw_count": len(next_fdrs),
            "gw2_fdr": float(np.mean(gw2_fdrs)) if gw2_fdrs else (float(np.mean(next_fdrs)) if next_fdrs else 3.0),
            "gw2_count": gw2_count if (start_gw + 1) <= max_gw else len(next_fdrs),
            "horizon_fdr_sum": fdr_factors_sum,
            "horizon_gw_count": total_matches,
            "horizon_summary": " • ".join(per_gw_details),
        }
    return summary_map


def fetch_user_picks(team_id: int, gw: int):
    for target_gw in range(gw, 0, -1):
        try:
            r = requests.get(f"{BASE_URL}entry/{team_id}/event/{target_gw}/picks/", timeout=15)
            if r.status_code == 200:
                data = r.json()
                picks = [int(p["element"]) for p in data.get("picks", []) if "element" in p]
                bank = data.get("entry_history", {}).get("bank", 0) / 10.0
                return picks, bank, target_gw
        except Exception:
            continue
    return [], 0.0, None


@st.cache_data(ttl=3600)
def train_dual_xgboost(player_ids: tuple, pos_codes: tuple):
    rows = []
    latest_feats = {}

    for pid, pos_code in zip(player_ids, pos_codes):
        try:
            r = requests.get(f"{BASE_URL}element-summary/{pid}/", timeout=12)
            if r.status_code != 200:
                continue
            hist = r.json().get("history", [])
            if len(hist) < 4:
                continue

            hdf = pd.DataFrame(hist)
            for col in ["total_points", "minutes", "bps", "ict_index", "expected_goals", "expected_assists"]:
                hdf[col] = pd.to_numeric(hdf[col], errors="coerce").fillna(0.0) if col in hdf.columns else 0.0
            hdf["was_home_num"] = hdf["was_home"].astype(int)
            hdf["mins_ratio"] = np.clip(hdf["minutes"] / 90.0, 0.0, 1.0)

            hdf["pts_r3"] = hdf["total_points"].shift(1).rolling(3, min_periods=1).mean()
            hdf["min_ratio_r3"] = hdf["mins_ratio"].shift(1).rolling(3, min_periods=1).mean()
            hdf["bps_r3"] = hdf["bps"].shift(1).rolling(3, min_periods=1).mean()
            hdf["ict_r3"] = hdf["ict_index"].shift(1).rolling(3, min_periods=1).mean()
            hdf["xg_r3"] = hdf["expected_goals"].shift(1).rolling(3, min_periods=1).mean()
            hdf["xa_r3"] = hdf["expected_assists"].shift(1).rolling(3, min_periods=1).mean()
            hdf["pos_code"] = pos_code

            valid = hdf.dropna(subset=["pts_r3"])
            for _, row in valid.iterrows():
                rows.append({
                    "round": int(row.get("round", 0)),
                    "pos_code": int(row["pos_code"]),
                    "was_home_num": int(row["was_home_num"]),
                    "pts_r3": float(row["pts_r3"]),
                    "min_ratio_r3": float(row["min_ratio_r3"]),
                    "bps_r3": float(row["bps_r3"]),
                    "ict_r3": float(row["ict_r3"]),
                    "xg_r3": float(row["xg_r3"]),
                    "xa_r3": float(row["xa_r3"]),
                    "target_pts": float(row["total_points"]),
                    "target_mins_ratio": float(row["mins_ratio"]),
                })

            tail3 = hdf.tail(3)
            latest_feats[pid] = {
                "pos_code": int(pos_code),
                "was_home_num": 1,
                "pts_r3": float(tail3["total_points"].mean()),
                "min_ratio_r3": float(tail3["mins_ratio"].mean()),
                "bps_r3": float(tail3["bps"].mean()),
                "ict_r3": float(tail3["ict_index"].mean()),
                "xg_r3": float(tail3["expected_goals"].mean()),
                "xa_r3": float(tail3["expected_assists"].mean()),
            }
            time.sleep(0.01)
        except Exception:
            continue

    if len(rows) < 60:
        return {}, {}

    train_df = pd.DataFrame(rows).sort_values("round")
    feat_cols = ["pos_code", "was_home_num", "pts_r3", "min_ratio_r3", "bps_r3", "ict_r3", "xg_r3", "xa_r3"]

    pts_model = XGBRegressor(
        n_estimators=120, max_depth=4, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, random_state=42,
    )
    min_model = XGBRegressor(
        n_estimators=100, max_depth=4, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, random_state=42,
    )

    pts_model.fit(train_df[feat_cols], train_df["target_pts"])
    min_model.fit(train_df[feat_cols], train_df["target_mins_ratio"])

    pred_df = pd.DataFrame.from_dict(latest_feats, orient="index")[feat_cols]
    pts_preds = dict(zip(pred_df.index, np.clip(pts_model.predict(pred_df), 0.0, 20.0)))
    min_preds = dict(zip(pred_df.index, np.clip(min_model.predict(pred_df), 0.0, 1.0)))

    return pts_preds, min_preds


def score_players(
    df: pd.DataFrame,
    fix_map: dict,
    pts_preds: dict,
    min_preds: dict,
    horizon: int,
    w_ml: float,
    w_ep: float,
    w_form: float,
    w_fdr: float,
    min_chance: float,
    play_style: str,
    diff_strength: float,
    budget_utilization_weight: float = 0.04,
) -> pd.DataFrame:
    out = df.copy()
    out["next_fdr"] = out["team"].map(lambda t: fix_map[t]["next_fdr"])
    out["fdr_text"] = out["next_fdr"].map(fdr_label)
    out["next_opp"] = out["team"].map(lambda t: fix_map[t]["next_opp"])
    out["next_gw_count"] = out["team"].map(lambda t: fix_map[t]["next_gw_count"])
    out["gw2_fdr"] = out["team"].map(lambda t: fix_map[t]["gw2_fdr"])
    out["gw2_count"] = out["team"].map(lambda t: fix_map[t]["gw2_count"])
    out["horizon_fdr_sum"] = out["team"].map(lambda t: fix_map[t]["horizon_fdr_sum"])
    out["horizon_gw_count"] = out["team"].map(lambda t: fix_map[t]["horizon_gw_count"])
    out["horizon_summary"] = out["team"].map(lambda t: fix_map[t]["horizon_summary"])

    out["xgb_pts_1gw"] = out["id"].map(pts_preds).fillna(out["ep_next_num"])
    out["xgb_min_ratio"] = out["id"].map(min_preds).fillna(out["chance"])

    effective_play_prob = np.clip(out["chance"] * (0.65 + 0.35 * out["xgb_min_ratio"]), 0.0, 1.0)
    out["play_prob_pct"] = np.round(effective_play_prob * 100.0, 0).astype(int)

    next_fdr_mult = np.clip(1.0 + (3.0 - out["next_fdr"]) * 0.12 * w_fdr, 0.65, 1.40)
    denom = max(w_ml + w_ep + w_form, 1e-6)
    base_1gw = (
        w_ml * out["xgb_pts_1gw"]
        + w_ep * out["ep_next_num"]
        + w_form * (out["form_num"] * 0.60 + out["ppg_num"] * 0.40)
    ) / denom

    raw_1gw = base_1gw * next_fdr_mult * np.where(out["next_gw_count"] > 0, out["next_gw_count"], 0.0)
    out["next_xpts"] = np.where(out["chance"] >= min_chance, raw_1gw * effective_play_prob, 0.0)

    gw2_fdr_mult = np.clip(1.0 + (3.0 - out["gw2_fdr"]) * 0.12 * w_fdr, 0.65, 1.40)
    raw_gw2 = base_1gw * gw2_fdr_mult * np.where(out["gw2_count"] > 0, out["gw2_count"], 0.0)
    out["gw2_xpts"] = np.where(out["chance"] >= min_chance, raw_gw2 * effective_play_prob, 0.0)
    out["two_gw_xpts"] = out["next_xpts"] + out["gw2_xpts"]

    adj_horizon_sum = out["horizon_fdr_sum"] * np.where(
        w_fdr == 1.0,
        1.0,
        (1.0 + (out["horizon_fdr_sum"] / max(horizon, 1) - 1.0) * w_fdr),
    )
    avg_h_pts = base_1gw * (adj_horizon_sum / max(horizon, 1))
    out["horizon_avg_xpts"] = np.where(out["chance"] >= min_chance, avg_h_pts * effective_play_prob, 0.0)

    out["expected_pts"] = 0.65 * out["next_xpts"] + 0.35 * out["horizon_avg_xpts"]

    max_x = max(float(out["expected_pts"].max()), 1.0)
    cap_share_est = np.clip((out["expected_pts"] / max_x) ** 3, 0.0, 1.0) * 0.45
    out["est_eo_pct"] = out["ownership"] * (1.0 + cap_share_est)

    cost_scale = np.clip((out["cost"] - 4.0) / 8.0, 0.0, 1.5)
    own_norm = np.clip(out["ownership"] / 100.0, 0.0, 1.0)
    base_opt = out["expected_pts"] * (1.0 + budget_utilization_weight * cost_scale)

    if play_style == "เน้นปลอดภัย (ตัวฮิต/กันแต้มหลุด)":
        out["opt_score"] = base_opt * (1.0 + diff_strength * own_norm * 0.25)
    elif play_style == "เน้นฉีกแซง (ตัวคนถือน้อย/ลุ้นแซง)":
        out["opt_score"] = base_opt * (1.0 + diff_strength * (1.0 - own_norm) * 0.25)
    else:
        out["opt_score"] = base_opt

    ceiling_boost = 1.0 + 0.15 * np.clip(out["expected_pts"] / max_x, 0.0, 1.0)
    out["captain_score"] = out["next_xpts"] * ceiling_boost * np.where(effective_play_prob >= 0.75, 1.0, 0.55)
    return out


def optimize_squad(
    df: pd.DataFrame,
    budget: float = 100.0,
    max_per_team: int = 3,
    bench_boost: bool = False,
    min_bench_prob: float = 0.50,
    owned_ids: set | None = None,
    free_transfers: int = 1,
    hit_cost: float = 4.0,
    max_hits: int = 2,
):
    d = df.reset_index(drop=True)
    n = len(d)
    score = d["opt_score"].to_numpy()
    costs = d["cost"].to_numpy()
    play_prob = (d["play_prob_pct"].to_numpy() / 100.0)

    use_transfer_model = owned_ids is not None and len(owned_ids) == 15
    if use_transfer_model:
        is_new = np.array([0.0 if int(pid) in owned_ids else 1.0 for pid in d["id"]], dtype=float)
        total_vars = 3 * n + 1
        c = np.zeros(total_vars)
        if bench_boost:
            c[0:n] = -score
            c[2 * n : 3 * n] = -score
        else:
            c[n : 2 * n] = -score
            c[2 * n : 3 * n] = -score
        c[-1] = hit_cost
    else:
        total_vars = 3 * n
        c = np.zeros(total_vars)
        if bench_boost:
            c[0:n] = -score
            c[2 * n : 3 * n] = -score
        else:
            c[n : 2 * n] = -score
            c[2 * n : 3 * n] = -score

    integrality = np.ones(total_vars)
    lb = np.zeros(total_vars)
    ub = np.ones(total_vars)
    if use_transfer_model:
        ub[-1] = float(max_hits)

    rows, lbs, ubs = [], [], []

    def add_row(coeffs, low, high):
        r = np.zeros(total_vars)
        r[: len(coeffs)] = coeffs
        rows.append(r)
        lbs.append(low)
        ubs.append(high)

    add_row(costs, -np.inf, budget)
    for pos, cnt in {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}.items():
        add_row((d["pos"] == pos).astype(float).to_numpy(), cnt, cnt)
    for tid in d["team"].unique():
        add_row((d["team"] == tid).astype(float).to_numpy(), -np.inf, max_per_team)

    for i in range(n):
        r = np.zeros(total_vars)
        r[i] = -1.0
        r[n + i] = 1.0
        rows.append(r)
        lbs.append(-np.inf)
        ubs.append(0.0)

    r_xi = np.zeros(total_vars)
    r_xi[n : 2 * n] = 1.0
    rows.append(r_xi)
    lbs.append(11.0)
    ubs.append(11.0)

    for pos, (p_min, p_max) in FORMATION_LIMITS.items():
        r_p = np.zeros(total_vars)
        r_p[n : 2 * n] = (d["pos"] == pos).astype(float).to_numpy()
        rows.append(r_p)
        lbs.append(float(p_min))
        ubs.append(float(p_max))

    for i in range(n):
        r = np.zeros(total_vars)
        r[n + i] = -1.0
        r[2 * n + i] = 1.0
        rows.append(r)
        lbs.append(-np.inf)
        ubs.append(0.0)

    r_cap = np.zeros(total_vars)
    r_cap[2 * n : 3 * n] = 1.0
    rows.append(r_cap)
    lbs.append(1.0)
    ubs.append(1.0)

    if not bench_boost and min_bench_prob > 0:
        r_bench_prob = np.zeros(total_vars)
        r_bench_prob[0:n] = play_prob
        r_bench_prob[n : 2 * n] = -play_prob
        rows.append(r_bench_prob)
        lbs.append(float(min_bench_prob * 4.0))
        ubs.append(np.inf)

    if use_transfer_model:
        r_tr = np.zeros(total_vars)
        r_tr[0:n] = is_new
        r_tr[-1] = -1.0
        rows.append(r_tr)
        lbs.append(-np.inf)
        ubs.append(float(free_transfers))

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.vstack(rows), lbs, ubs),
    )
    if not res.success or res.x is None:
        return None

    sol = np.round(res.x)
    s_sel = sol[0:n].astype(bool)
    x_sel = sol[n : 2 * n].astype(bool)
    c_sel = sol[2 * n : 3 * n].astype(bool)
    extra_tr = int(round(sol[-1])) if use_transfer_model else 0

    squad_df = d[s_sel].copy()
    squad_df["is_starter"] = x_sel[s_sel]
    squad_df["is_captain"] = c_sel[s_sel]
    squad_df["transfer_th"] = (
        squad_df["id"].map(lambda pid: "เก็บไว้" if int(pid) in owned_ids else "ซื้อใหม่")
        if use_transfer_model
        else "จัดใหม่"
    )
    return squad_df, extra_tr


def assemble_lineup_view(
    squad_df: pd.DataFrame,
    starter_ids: set[int],
    captain_id: int,
    custom_bench_order: list[int] | None,
    bench_boost: bool,
    extra_tr: int,
    hit_cost: float,
):
    df = squad_df.copy()
    df["is_starter"] = df["id"].astype(int).isin(starter_ids)
    valid_starters = df[df["is_starter"]]
    if valid_starters.empty:
        return None

    if captain_id not in set(valid_starters["id"].astype(int)):
        captain_id = int(valid_starters.sort_values("captain_score", ascending=False).iloc[0]["id"])

    df["is_captain"] = df["id"].astype(int) == captain_id
    vc_candidates = df[df["is_starter"] & (~df["is_captain"])]
    vc_id = int(vc_candidates.sort_values("captain_score", ascending=False).iloc[0]["id"]) if not vc_candidates.empty else -1

    df["role_th"] = np.where(
        df["is_captain"],
        "กัปตัน (C 2x)",
        np.where(df["id"].astype(int) == vc_id, "รองกัปตัน (VC)", np.where(df["is_starter"], "ตัวจริง", "ตัวสำรอง")),
    )

    starters = df[df["is_starter"]].sort_values(["element_type", "next_xpts"], ascending=[True, False]).reset_index(drop=True)
    bench_pool = df[~df["is_starter"]].copy()

    if custom_bench_order:
        order_map = {pid: idx for idx, pid in enumerate(custom_bench_order)}
        bench_pool["_b_rank"] = bench_pool["id"].astype(int).map(lambda x: order_map.get(x, 999))
        bench = bench_pool.sort_values(["_b_rank", "next_xpts"], ascending=[True, False]).drop(columns=["_b_rank"]).reset_index(drop=True)
    else:
        bench_outfield = bench_pool[bench_pool["pos"] != "GK"].sort_values("next_xpts", ascending=False)
        bench_gk = bench_pool[bench_pool["pos"] == "GK"]
        bench = pd.concat([bench_outfield, bench_gk], ignore_index=True)

    starters["slot_th"] = "ตัวจริง 11 คน"
    bench["slot_th"] = [f"สำรอง {i+1}" for i in range(len(bench))]

    n_gk = int((starters["pos"] == "GK").sum())
    n_def = int((starters["pos"] == "DEF").sum())
    n_mid = int((starters["pos"] == "MID").sum())
    n_fwd = int((starters["pos"] == "FWD").sum())

    valid_formation = (
        len(starters) == 11
        and n_gk == 1
        and (3 <= n_def <= 5)
        and (2 <= n_mid <= 5)
        and (1 <= n_fwd <= 3)
    )

    xi_pts = float(starters["next_xpts"].sum())
    cap_bonus = float(starters.loc[starters["is_captain"], "next_xpts"].sum())
    bench_pts = float(bench["next_xpts"].sum())
    hit_penalty = float(extra_tr * hit_cost)
    net_pts = (xi_pts + cap_bonus + (bench_pts if bench_boost else 0.0)) - hit_penalty

    summary = {
        "formation": f"{n_def}-{n_mid}-{n_fwd}",
        "valid_formation": valid_formation,
        "squad_ids": set(df["id"].astype(int).tolist()),
        "total_cost": float(df["cost"].sum()),
        "xi_xpts": xi_pts,
        "cap_bonus": cap_bonus,
        "bench_xpts": bench_pts,
        "hit_penalty": hit_penalty,
        "extra_transfers": extra_tr,
        "net_pts": net_pts,
        "captain_name": starters.loc[starters["is_captain"], "web_name"].iloc[0] if starters["is_captain"].any() else "-",
        "vc_name": starters.loc[starters["id"].astype(int) == vc_id, "web_name"].iloc[0] if vc_id != -1 else "-",
        "transfers_in": df[df["transfer_th"] == "ซื้อใหม่"]["web_name"].tolist(),
    }
    return starters, bench, summary


def render_mobile_friendly_pitch(starters: pd.DataFrame, bench: pd.DataFrame):
    st.markdown(
        """
        <style>
        .pitch-box {
            background: linear-gradient(180deg, #134e2a 0%, #196838 50%, #134e2a 100%);
            border: 2px solid rgba(255,255,255,0.4);
            border-radius: 16px;
            padding: 16px 12px;
            margin-bottom: 14px;
        }
        .pitch-line-label {
            color: #ecfccb;
            font-size: 0.92rem;
            font-weight: 800;
            margin: 6px 0 8px 0;
        }
        .player-card {
            background: rgba(15, 23, 42, 0.92);
            border: 1px solid rgba(255, 255, 255, 0.25);
            border-radius: 12px;
            padding: 10px 8px;
            text-align: center;
            color: #f8fafc;
            margin-bottom: 8px;
        }
        .player-card.cap {
            border: 2.5px solid #facc15;
            background: rgba(30, 27, 75, 0.95);
        }
        .player-card.vc {
            border: 2px solid #38bdf8;
        }
        .p-name {
            font-weight: 800;
            font-size: 1.02rem;
            line-height: 1.25;
            word-break: break-word;
        }
        .p-sub {
            font-size: 0.85rem;
            color: #e2e8f0;
            margin-top: 3px;
            line-height: 1.25;
        }
        .p-pts {
            font-size: 0.94rem;
            font-weight: 800;
            color: #4ade80;
            margin-top: 4px;
        }
        .badge-c {
            display: inline-block;
            background: #facc15;
            color: #0f172a;
            font-weight: 900;
            font-size: 0.78rem;
            padding: 2px 7px;
            border-radius: 999px;
            margin-left: 4px;
        }
        .badge-vc {
            display: inline-block;
            background: #38bdf8;
            color: #0f172a;
            font-weight: 900;
            font-size: 0.78rem;
            padding: 2px 7px;
            border-radius: 999px;
            margin-left: 4px;
        }
        @media (max-width: 768px) {
            .pitch-box { padding: 12px 8px; border-radius: 12px; }
            .pitch-line-label { font-size: 1.0rem; }
            .player-card { padding: 10px 6px; }
            .p-name { font-size: 1.08rem; }
            .p-sub { font-size: 0.92rem; }
            .p-pts { font-size: 1.02rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    def render_row(row_df: pd.DataFrame, title: str):
        if row_df.empty:
            return
        st.markdown(f'<div class="pitch-line-label">{title}</div>', unsafe_allow_html=True)
        cols = st.columns(len(row_df))
        for col, (_, p) in zip(cols, row_df.iterrows()):
            is_c = bool(p["is_captain"])
            is_vc = p["role_th"] == "รองกัปตัน (VC)"
            card_cls = "player-card cap" if is_c else ("player-card vc" if is_vc else "player-card")
            badge = '<span class="badge-c">C 2x</span>' if is_c else ('<span class="badge-vc">VC</span>' if is_vc else "")
            with col:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div class="p-name">{p['web_name']}{badge}</div>
                        <div class="p-sub">{p['team_name']} • {p['next_opp']}</div>
                        <div class="p-pts">{p['next_xpts']:.1f} แต้ม • ลง {p['play_prob_pct']}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown('<div class="pitch-box">', unsafe_allow_html=True)
    render_row(starters[starters["pos"] == "FWD"], "กองหน้า (FWD)")
    render_row(starters[starters["pos"] == "MID"], "กองกลาง (MID)")
    render_row(starters[starters["pos"] == "DEF"], "กองหลัง (DEF)")
    render_row(starters[starters["pos"] == "GK"], "ผู้รักษาประตู (GK)")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("**ตัวสำรอง 4 คน (เรียงลำดับเปลี่ยนตัวอัตโนมัติ)**")
    b_cols = st.columns(len(bench))
    for col, (_, p) in zip(b_cols, bench.iterrows()):
        with col:
            st.markdown(
                f"""
                <div class="player-card">
                    <div class="p-name">{p['slot_th']}: {p['web_name']}</div>
                    <div class="p-sub">{p['pos_th']} • {p['team_name']} • {p['next_opp']}</div>
                    <div class="p-pts">{p['next_xpts']:.1f} แต้ม • ลง {p['play_prob_pct']}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def build_quick_copy_text(next_gw: int, starters: pd.DataFrame, bench: pd.DataFrame, summary: dict) -> str:
    lines = [
        f"แผนจัดตัว FPL สัปดาห์ GW{next_gw} (ระบบ {summary['formation']})",
        f"กัปตัน (2x): {summary['captain_name']} | รองกัปตัน: {summary['vc_name']}",
        f"แต้มคาดหวังสุทธิ: {summary['net_pts']:.1f} แต้ม | ใช้งบ £{summary['total_cost']:.1f}m",
    ]
    if summary["transfers_in"]:
        lines.append(f"ตัวที่แนะนำให้ซื้อเข้า: {', '.join(summary['transfers_in'])} (หัก -{summary['hit_penalty']:.0f} แต้ม)")

    lines.append("\n--- 11 ตัวจริง ---")
    for _, p in starters.iterrows():
        mark = " [C 2x]" if p["is_captain"] else (" [VC]" if p["role_th"] == "รองกัปตัน (VC)" else "")
        lines.append(f"• {p['web_name']} ({p['team_name']}, {p['pos_th']}){mark} — {p['next_xpts']:.1f} แต้ม ({p['next_opp']})")

    lines.append("\n--- 4 ตัวสำรอง ---")
    for _, p in bench.iterrows():
        lines.append(f"• {p['slot_th']}: {p['web_name']} ({p['team_name']}, {p['pos_th']}) — {p['next_xpts']:.1f} แต้ม")

    return "\n".join(lines)


# --- Sidebar ---
with st.sidebar:
    st.header("ตั้งค่าการจัดตัว")
    quick_mode = st.checkbox("โหมดดูไวหน้าเดียว (ซ่อนส่วนเสริม)", value=False)
    play_style = st.selectbox(
        "สไตล์การเล่นในสัปดาห์นี้",
        [
            "สมดุล (เน้นแต้มรวมสูงสุด)",
            "เน้นปลอดภัย (ตัวฮิต/กันแต้มหลุด)",
            "เน้นฉีกแซง (ตัวคนถือน้อย/ลุ้นแซง)",
        ],
        index=0,
    )
    horizon = st.slider("มองตารางแข่งล่วงหน้า (สัปดาห์)", 1, 5, 3)
    budget = st.number_input("งบประมาณทีม (£m)", min_value=80.0, max_value=120.0, value=100.0, step=0.5)
    bench_boost = st.checkbox("ใช้ชิป Bench Boost", value=False)

    st.divider()
    st.subheader("อิงจากทีมปัจจุบัน (ถ้ามี)")
    use_team = st.checkbox("ดึงรายชื่อจาก FPL Team ID", value=False)
    team_id_input = st.text_input("กรอก FPL Team ID", placeholder="เช่น 123456")
    free_transfers = st.number_input("โควตาเปลี่ยนตัวฟรีที่มี", min_value=0, max_value=5, value=1)
    max_hits = st.number_input("ยอมโดนหักแต้มสูงสุด (-4/ครั้ง)", min_value=0, max_value=5, value=1)

    with st.expander("ตั้งค่าขั้นสูง (น้ำหนักคะแนน & AI)"):
        use_xgb = st.checkbox("ใช้โมเดล AI ทำนายคะแนนและนาทีลงสนาม", value=True)
        train_top_n = st.slider("จำนวนนักเตะหลักที่นำมาเทรน AI", 40, 140, 60, 10)
        budget_util_w = st.slider("น้ำหนักความคุ้มค่าการใช้งบ", 0.0, 0.15, 0.04, 0.01)
        min_bench_prob = st.slider("โอกาสลงสนามขั้นต่ำของตัวสำรอง", 0.0, 1.0, 0.50, 0.05)
        diff_strength = st.slider("ระดับความเข้มของสไตล์ปลอดภัย/ฉีกแซง", 0.0, 1.5, 0.6, 0.1)
        w_ml = st.slider("น้ำหนัก AI", 0.0, 2.0, 1.1, 0.1)
        w_ep = st.slider("น้ำหนักแต้มคาดหวังจาก FPL", 0.0, 2.0, 0.9, 0.1)
        w_form = st.slider("น้ำหนักฟอร์มล่าสุด", 0.0, 2.0, 0.5, 0.1)
        w_fdr = st.slider("น้ำหนักความยากคู่แข่ง", 0.0, 2.0, 1.0, 0.1)
        min_chance = st.slider("โอกาสลงสนามขั้นต่ำ", 0.0, 1.0, 0.60, 0.05)
        max_per_team = st.selectbox("สูงสุดต่อสโมสร", [2, 3, 4], index=1)

# --- โหลดข้อมูล ---
try:
    raw_df, fixtures, team_short, next_gw, max_gw, finished_gws = fetch_fpl_core()
except Exception:
    st.error("ไม่สามารถเชื่อมต่อข้อมูล FPL ได้ชั่วคราว ลองกดรีเฟรชหน้าเว็บอีกครั้งครับ")
    st.stop()

st.title("ผู้ช่วยจัดตัว FPL Ultimate Suite")
st.caption(f"เป้าหมาย: **GW{next_gw}** | มองตารางล่วงหน้า **{horizon} สัปดาห์** | โหมด: **{play_style}**")

pts_preds, min_preds = {}, {}
if use_xgb:
    candidates = raw_df.sort_values(["minutes_num", "ep_next_num"], ascending=False).head(train_top_n)
    with st.spinner("กำลังคำนวณฟอร์ม โอกาสลงสนาม และตารางแข่ง..."):
        pts_preds, min_preds = train_dual_xgboost(
            tuple(candidates["id"].tolist()),
            tuple(candidates["element_type"].tolist()),
        )

fix_map = build_multi_gw_fixture_map(fixtures, team_short, next_gw, horizon, max_gw)
pool_df = raw_df[
    (raw_df["status"] == "a") | ((raw_df["status"] == "d") & (raw_df["chance"] >= min_chance))
].copy()
scored_df = score_players(
    pool_df,
    fix_map=fix_map,
    pts_preds=pts_preds,
    min_preds=min_preds,
    horizon=horizon,
    w_ml=w_ml if use_xgb else 0.0,
    w_ep=w_ep,
    w_form=w_form,
    w_fdr=w_fdr,
    min_chance=min_chance,
    play_style=play_style,
    diff_strength=diff_strength,
    budget_utilization_weight=budget_util_w,
)

owned_ids = None
effective_budget = float(budget)
if use_team and team_id_input.strip().isdigit():
    tid = int(team_id_input.strip())
    picks, bank, used_gw = fetch_user_picks(tid, min(next_gw, max_gw))
    if len(picks) == 15:
        owned_ids = set(picks)
        current_squad_val = float(raw_df[raw_df["id"].isin(owned_ids)]["cost"].sum())
        effective_budget = round(current_squad_val + bank, 2)
        st.success(f"ดึงทีม ID `{tid}` จาก GW{used_gw} แล้ว — งบพร้อมใช้ทั้งหมด **£{effective_budget:.1f}m** (เงินในคลัง £{bank:.1f}m)")

        my_owned_df = scored_df[scored_df["id"].isin(owned_ids)]
        risky_owned = my_owned_df[my_owned_df["price_pressure_idx"] <= -5.0].sort_values("price_pressure_idx")
        if not risky_owned.empty:
            risk_items = [f"{r['web_name']} ({r['price_trend_th']})" for _, r in risky_owned.iterrows()]
            st.warning(f"**แจ้งเตือนความเสี่ยงลงราคาในทีมเรา:** {', '.join(risk_items)}")
    else:
        st.warning("หาข้อมูลทีม 15 คนของ Team ID นี้ไม่เจอ ระบบจะจัดทีมใหม่ให้แทนครับ")

opt_raw = optimize_squad(
    scored_df,
    budget=effective_budget,
    max_per_team=max_per_team,
    bench_boost=bench_boost,
    min_bench_prob=min_bench_prob,
    owned_ids=owned_ids,
    free_transfers=int(free_transfers),
    hit_cost=4.0,
    max_hits=int(max_hits),
)

if opt_raw is None:
    st.error("เงื่อนไขที่ตั้งไว้เข้มงวดเกินไปจนจัดทีมไม่ได้ ลองลดโอกาสลงสนามขั้นต่ำหรือเพิ่มจำนวนครั้งที่ยอมโดนหักแต้มครับ")
    st.stop()

squad_df, extra_tr = opt_raw


def default_starter_ids(sq: pd.DataFrame) -> set[int]:
    chosen = set()
    for pos, (p_min, _) in FORMATION_LIMITS.items():
        sub = sq[sq["pos"] == pos].sort_values("opt_score", ascending=False).head(p_min)
        chosen.update(sub["id"].astype(int).tolist())
    rem = sq[~sq["id"].astype(int).isin(chosen)].sort_values("opt_score", ascending=False)
    for _, r in rem.iterrows():
        if len(chosen) >= 11:
            break
        chosen.add(int(r["id"]))
    return chosen


auto_starter_ids = default_starter_ids(squad_df)
auto_cap_id = int(squad_df[squad_df["id"].astype(int).isin(auto_starter_ids)].sort_values("captain_score", ascending=False).iloc[0]["id"])

st.subheader("ปรับตัวจริง-สำรอง ลำดับสำรอง 1–4 และกัปตันได้เอง")
manual_swap = st.checkbox("เปิดโหมดปรับตัวจริง-สำรอง ลำดับสำรอง และกัปตันเอง", value=False)

custom_bench_order = None
if manual_swap:
    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        options_map = {
            f"{r['web_name']} ({r['pos_th']}, {r['team_name']}) — {r['next_xpts']:.1f} แต้ม": int(r["id"])
            for _, r in squad_df.sort_values(["element_type", "next_xpts"], ascending=[True, False]).iterrows()
        }
        reverse_map = {v: k for k, v in options_map.items()}
        default_labels = [reverse_map[pid] for pid in auto_starter_ids if pid in reverse_map]
        picked_labels = st.multiselect(
            "เลือกรายชื่อตัวจริง 11 คน (โกล 1, หลัง 3–5, กลาง 2–5, หน้า 1–3)",
            options=list(options_map.keys()),
            default=default_labels,
        )
        chosen_starter_ids = {options_map[lbl] for lbl in picked_labels}
    with col_s2:
        cap_pool = squad_df[squad_df["id"].astype(int).isin(chosen_starter_ids)]
        if cap_pool.empty:
            cap_pool = squad_df
        cap_options = {f"{r['web_name']} ({r['next_xpts']:.1f} แต้ม)": int(r["id"]) for _, r in cap_pool.iterrows()}
        cap_rev = {v: k for k, v in cap_options.items()}
        default_cap_lbl = cap_rev.get(auto_cap_id, list(cap_options.keys())[0])
        picked_cap_lbl = st.selectbox("เลือกกัปตัน (ได้แต้ม 2 เท่า)", options=list(cap_options.keys()), index=list(cap_options.keys()).index(default_cap_lbl))
        chosen_cap_id = cap_options[picked_cap_lbl]

    bench_candidates = squad_df[~squad_df["id"].astype(int).isin(chosen_starter_ids)]
    if len(bench_candidates) == 4:
        b_map = {
            f"{r['web_name']} ({r['pos_th']}, {r['team_name']}, {r['next_xpts']:.1f} แต้ม)": int(r["id"])
            for _, r in bench_candidates.iterrows()
        }
        b_labels = list(b_map.keys())
        b_cols = st.columns(4)
        selected_bench_ids = []
        used_lbls = set()
        for idx_b, b_col in enumerate(b_cols):
            avail = [x for x in b_labels if x not in used_lbls]
            with b_col:
                pick_b = st.selectbox(f"สำรองลำดับ {idx_b + 1}", options=avail, key=f"bench_slot_{idx_b}")
                used_lbls.add(pick_b)
                selected_bench_ids.append(b_map[pick_b])
        custom_bench_order = selected_bench_ids
else:
    chosen_starter_ids = auto_starter_ids
    chosen_cap_id = auto_cap_id

assembled = assemble_lineup_view(
    squad_df=squad_df,
    starter_ids=chosen_starter_ids,
    captain_id=chosen_cap_id,
    custom_bench_order=custom_bench_order,
    bench_boost=bench_boost,
    extra_tr=extra_tr,
    hit_cost=4.0,
)
if assembled is None:
    st.warning("ต้องมีผู้เล่นตัวจริงอย่างน้อย 1 คนครับ")
    st.stop()

starters, bench, summary = assembled

if not summary["valid_formation"]:
    st.warning(
        f"ตอนนี้จัดตัวจริงได้ {len(starters)} คน (ระบบ {summary['formation']}) — กติกา FPL ตัวจริงต้องมี 11 คน "
        f"(โกล 1, หลัง 3–5, กลาง 2–5, หน้า 1–3) ครับ"
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric("กัปตัน (2x)", summary["captain_name"], help=f"รองกัปตัน: {summary['vc_name']}")
m2.metric("แต้มคาดหวังสุทธิ", f"{summary['net_pts']:.1f} แต้ม")
m3.metric("ระบบทีมตัวจริง", summary["formation"])
m4.metric("ใช้งบประมาณ", f"£{summary['total_cost']:.1f}m / £{effective_budget:.1f}m")

if summary["transfers_in"]:
    st.success(
        f"**แนะนำเปลี่ยนตัวเข้า:** **{', '.join(summary['transfers_in'])}** "
        f"(โดนหักแต้มรวม **-{summary['hit_penalty']:.0f}** แต้ม)"
    )

full_15_df = pd.concat([starters, bench], ignore_index=True)
export_records = [
    {
        "gw": next_gw,
        "id": int(r["id"]),
        "name": r["web_name"],
        "team": r["team_name"],
        "pos": r["pos"],
        "role": r["role_th"],
        "slot": r["slot_th"],
        "cost": float(r["cost"]),
        "next_xpts": round(float(r["next_xpts"]), 2),
        "is_starter": bool(r["is_starter"]),
        "is_captain": bool(r["is_captain"]),
    }
    for _, r in full_15_df.iterrows()
]
json_payload = json.dumps(
    {
        "gw": next_gw,
        "formation": summary["formation"],
        "captain": summary["captain_name"],
        "net_expected_pts": round(summary["net_pts"], 2),
        "players": export_records,
    },
    ensure_ascii=False,
    indent=2,
)
csv_payload = pd.DataFrame(export_records).to_csv(index=False).encode("utf-8-sig")

col_dl1, col_dl2, col_up = st.columns([1, 1, 2])
with col_dl1:
    st.download_button("บันทึกทีมเป็นไฟล์ JSON", data=json_payload, file_name=f"fpl_gw{next_gw}_squad.json", mime="application/json")
with col_dl2:
    st.download_button("บันทึกทีมเป็นไฟล์ CSV", data=csv_payload, file_name=f"fpl_gw{next_gw}_squad.csv", mime="text/csv")
with col_up:
    uploaded_prev = st.file_uploader("อัปโหลดไฟล์ JSON ที่เคยบันทึกไว้ เพื่อเทียบความต่างกับชุดนี้", type=["json"], label_visibility="collapsed")
    if uploaded_prev is not None:
        try:
            prev_data = json.load(uploaded_prev)
            prev_names = {p["name"] for p in prev_data.get("players", [])}
            curr_names = set(full_15_df["web_name"].tolist())
            added = sorted(curr_names - prev_names)
            removed = sorted(prev_names - curr_names)
            prev_pts = float(prev_data.get("net_expected_pts", 0.0))
            st.info(
                f"เทียบกับไฟล์เดิม ({prev_pts:.1f} แต้ม) → ชุดนี้ ({summary['net_pts']:.1f} แต้ม, ส่วนต่าง {summary['net_pts'] - prev_pts:+.1f} แต้ม) | "
                f"เพิ่มเข้ามา: {', '.join(added) if added else '-'} | เอาออก: {', '.join(removed) if removed else '-'}"
            )
        except Exception:
            st.warning("อ่านไฟล์ JSON ที่อัปโหลดไม่ได้ครับ")

if quick_mode:
    render_mobile_friendly_pitch(starters, bench)
    with st.expander("ข้อความสรุปพร้อมก๊อปปี้"):
        st.code(build_quick_copy_text(next_gw, starters, bench, summary), language="text")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "จัดทีมแบบเห็นภาพ & ก๊อปปี้ไว",
    "ตัวฮิต & ตัวฉีกแซง",
    "แนวโน้มราคา (กรองตำแหน่ง/ทีม)",
    "ราคาขายคืน & แผน 2 สัปดาห์",
])

with tab1:
    render_mobile_friendly_pitch(starters, bench)
    st.subheader("ข้อความสรุปสำหรับก๊อปปี้")
    st.code(build_quick_copy_text(next_gw, starters, bench, summary), language="text")

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("ตัวฮิตที่คนถือเยอะ (ถ้าไม่มีอาจโดนแซง)")
        st.dataframe(
            scored_df.sort_values("est_eo_pct", ascending=False)[[
                "web_name", "team_name", "pos_th", "cost", "ownership", "next_opp", "next_xpts"
            ]].head(10).rename(columns={
                "web_name": "นักเตะ", "team_name": "ทีม", "pos_th": "ตำแหน่ง",
                "cost": "ราคา", "ownership": "คนถือ (%)", "next_opp": "นัดถัดไป", "next_xpts": "แต้มคาดหวัง",
            }),
            use_container_width=True,
            hide_index=True,
        )
    with c2:
        st.subheader("ตัวฉีกคะแนน (คนถือน้อยกว่า 10% แต่แต้มดี)")
        diffs = scored_df[(scored_df["ownership"] < 10.0) & (scored_df["play_prob_pct"] >= 65)]
        st.dataframe(
            diffs.sort_values("expected_pts", ascending=False)[[
                "web_name", "team_name", "pos_th", "cost", "ownership", "next_opp", "next_xpts"
            ]].head(10).rename(columns={
                "web_name": "นักเตะ", "team_name": "ทีม", "pos_th": "ตำแหน่ง",
                "cost": "ราคา", "ownership": "คนถือ (%)", "next_opp": "นัดถัดไป", "next_xpts": "แต้มคาดหวัง",
            }),
            use_container_width=True,
            hide_index=True,
        )

with tab3:
    st.subheader("กรองดูแนวโน้มขึ้น-ลงราคาตามตำแหน่งและสโมสร")
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        pos_filter = st.selectbox("เลือกตำแหน่ง", ["ทั้งหมด", "โกล", "กองหลัง", "กองกลาง", "กองหน้า"], index=0)
    with f_col2:
        team_options = ["ทั้งหมด"] + sorted(scored_df["team_name"].dropna().unique().tolist())
        team_filter = st.selectbox("เลือกสโมสร", team_options, index=0)

    filtered_price = scored_df.copy()
    if pos_filter != "ทั้งหมด":
        filtered_price = filtered_price[filtered_price["pos_th"] == pos_filter]
    if team_filter != "ทั้งหมด":
        filtered_price = filtered_price[filtered_price["team_name"] == team_filter]

    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.markdown("**มีแนวโน้มขึ้นราคา**")
        rise_df = filtered_price.sort_values("price_pressure_idx", ascending=False)[[
            "web_name", "team_name", "pos_th", "cost", "price_trend_th", "price_pressure_idx", "next_xpts"
        ]].head(12).rename(columns={
            "web_name": "นักเตะ", "team_name": "ทีม", "pos_th": "ตำแหน่ง",
            "cost": "ราคา (£m)", "price_trend_th": "แนวโน้ม", "price_pressure_idx": "ดัชนีแรงซื้อ", "next_xpts": "แต้มคาดหวัง",
        })
        st.dataframe(rise_df, use_container_width=True, hide_index=True)

    with p_col2:
        st.markdown("**เสี่ยงลงราคา**")
        fall_df = filtered_price.sort_values("price_pressure_idx", ascending=True)[[
            "web_name", "team_name", "pos_th", "cost", "price_trend_th", "price_pressure_idx", "next_xpts"
        ]].head(12).rename(columns={
            "web_name": "นักเตะ", "team_name": "ทีม", "pos_th": "ตำแหน่ง",
            "cost": "ราคา (£m)", "price_trend_th": "แนวโน้ม", "price_pressure_idx": "ดัชนีแรงขาย", "next_xpts": "แต้มคาดหวัง",
        })
        st.dataframe(fall_df, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("คำนวณราคาขายคืนจริงของนักเตะในทีม")
    st.caption("กรอกราคาที่ซื้อมาตอนแรกของนักเตะเพื่อดูราคาขายคืนจริงในปัจจุบัน (ถ้าขายแล้วราคาขึ้น จะได้กำไรครึ่งหนึ่ง)")
    calc_players = full_15_df[["id", "web_name", "team_name", "pos_th", "cost", "price_trend_th"]].copy()
    purchase_map = {}
    p_grid = st.columns(3)
    for idx_p, (_, prow) in enumerate(calc_players.iterrows()):
        with p_grid[idx_p % 3]:
            p_cost = st.number_input(
                f"{prow['web_name']} (ปัจจุบัน £{prow['cost']:.1f}m)",
                min_value=3.5,
                max_value=20.0,
                value=float(prow["cost"]),
                step=0.1,
                key=f"buy_price_{prow['id']}",
            )
            purchase_map[int(prow["id"])] = float(p_cost)

    sell_rows = []
    for _, prow in calc_players.iterrows():
        pid = int(prow["id"])
        buy_c = purchase_map[pid]
        cur_c = float(prow["cost"])
        sell_c = compute_selling_price(buy_c, cur_c)
        sell_rows.append({
            "นักเตะ": prow["web_name"],
            "ทีม": prow["team_name"],
            "ตำแหน่ง": prow["pos_th"],
            "ราคาที่ซื้อ (£m)": round(buy_c, 1),
            "ราคาปัจจุบัน (£m)": round(cur_c, 1),
            "ราคาขายคืนจริง (£m)": round(sell_c, 1),
            "กำไรขายคืน (£m)": round(max(0.0, sell_c - buy_c), 1),
            "แนวโน้มราคา": prow["price_trend_th"],
        })
    st.dataframe(pd.DataFrame(sell_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("เทียบแผน: เปลี่ยนตัวสัปดาห์นี้ vs เก็บโควตาไว้ใช้ 2 สัปดาห์ (GW ถัดไป + GW+1)")
    xi_2gw = float(starters["two_gw_xpts"].sum() + starters.loc[starters["is_captain"], "two_gw_xpts"].sum())
    net_2gw_after_hits = xi_2gw - summary["hit_penalty"]

    c_roll1, c_roll2 = st.columns(2)
    c_roll1.metric("แต้มคาดหวังตัวจริง + กัปตัน รวม 2 สัปดาห์", f"{xi_2gw:.1f} แต้ม")
    c_roll2.metric("แต้มรวม 2 สัปดาห์หลังหักแต้มโอนเกิน", f"{net_2gw_after_hits:.1f} แต้ม")

    if summary["extra_transfers"] > 0:
        st.info(
            f"สัปดาห์นี้มีการโอนเกินโควตาฟรี {summary['extra_transfers']} ครั้ง (หัก -{summary['hit_penalty']:.0f} แต้ม) — "
            f"ควรทำเฉพาะเมื่อมั่นใจว่าตัวที่เปลี่ยนเข้ามาทำแต้มแซงค่าเสียโอกาสใน 2 สัปดาห์นี้ครับ"
        )
    elif len(summary["transfers_in"]) == 0 and free_transfers >= 1:
        st.success(
            f"สัปดาห์นี้ยังไม่จำเป็นต้องโอนตัวเพิ่ม สามารถ **เก็บโควตาฟรี (Roll)** ทบไปใช้ในสัปดาห์หน้าเพื่อมีทางเลือกเปลี่ยนตัวมากขึ้นได้ครับ"
        )
    else:
        st.success("แผนนี้ใช้โควตาโอนตัวภายในกรอบที่ตั้งไว้โดยไม่เสียแต้มติดลบครับ")
