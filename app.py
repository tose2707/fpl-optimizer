import difflib
import hmac
import requests
import pandas as pd
import numpy as np
import streamlit as st
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import CalibratedClassifierCV

# รองรับทั้ง scikit-learn เวอร์ชันใหม่ (>=1.6) และเวอร์ชันเก่า
try:
    from sklearn.frozen import FrozenEstimator
    def make_calibrator(model, method="sigmoid"):
        return CalibratedClassifierCV(FrozenEstimator(model), method=method)
except ImportError:
    def make_calibrator(model, method="sigmoid"):
        return CalibratedClassifierCV(model, method=method, cv="prefit")

# ==========================================
# 1. ตั้งค่าหน้าเว็บ & CSS ธีม Dark Mode
# ==========================================
st.set_page_config(page_title="AI Football Predictor & Value Bet", page_icon="⚽", layout="wide")

st.markdown("""
<style>
div[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-left: 4px solid #10B981;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    transition: transform 0.2s ease, border-color 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    border-color: #10B981;
    transform: translateY(-2px);
}
div[data-testid="stMetricLabel"] { color: #94A3B8; font-size: 0.95rem; font-weight: 600; }
div[data-testid="stMetricValue"] { color: #F8FAFC; font-size: 1.8rem; font-weight: 700; }

div[data-baseweb="tab-list"] {
    gap: 8px; background-color: #1E293B; padding: 6px;
    border-radius: 12px; border: 1px solid #334155;
}
button[data-baseweb="tab"] {
    background-color: transparent; border-radius: 8px; padding: 8px 16px;
    color: #94A3B8; font-weight: 600; transition: all 0.2s ease;
}
button[data-baseweb="tab"]:hover { color: #F8FAFC; background-color: rgba(255, 255, 255, 0.05); }
button[data-baseweb="tab"][aria-selected="true"] {
    background-color: rgba(16, 185, 129, 0.18); color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.4);
}
div[data-baseweb="tab-highlight"] { display: none; }

div.stButton > button, div.stFormSubmitButton > button {
    border-radius: 10px; font-weight: 600; padding: 0.5rem 1.2rem; transition: all 0.2s ease;
}
div.stButton > button[kind="secondary"], div.stFormSubmitButton > button[kind="secondary"] {
    background-color: #1E293B; color: #F8FAFC; border: 1px solid #334155;
}
div.stButton > button[kind="secondary"]:hover, div.stFormSubmitButton > button[kind="secondary"]:hover {
    border-color: #10B981; color: #10B981; transform: translateY(-1px);
}
div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
    background: linear-gradient(135deg, #10B981 0%, #059669 100%);
    color: #FFFFFF; border: none; box-shadow: 0 4px 14px rgba(16, 185, 129, 0.35);
}
div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 20px rgba(16, 185, 129, 0.55); transform: translateY(-2px);
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. ระบบล็อกรหัสผ่าน (ทำงานเฉพาะเมื่อตั้งค่า APP_PASSWORD ใน Secrets)
# ==========================================
def get_secret(key, default=""):
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default

APP_PASSWORD = get_secret("APP_PASSWORD", "")

def check_password():
    if not APP_PASSWORD:
        return True  # ถ้ารันในเครื่องแล้วยังไม่ได้ตั้งรหัสผ่าน ให้เข้าใช้งานได้เลย
    if st.session_state.get("password_correct", False):
        return True

    st.title("🔒 กรุณาเข้าสู่ระบบ")
    with st.form("login_form"):
        password = st.text_input("รหัสผ่าน (Password)", type="password")
        submitted = st.form_submit_button("เข้าสู่ระบบ", type="primary")
    if submitted:
        if hmac.compare_digest(password, APP_PASSWORD):
            st.session_state["password_correct"] = True
            st.rerun()
        else:
            st.error("❌ รหัสผ่านไม่ถูกต้อง")
    return False

if not check_password():
    st.stop()

# ==========================================
# 3. ตั้งค่าลีก & จับคู่ชื่อทีมอัตโนมัติ
# ==========================================
LEAGUES = {
    "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier League (อังกฤษ)": {"csv": "E0",  "odds_sport": "soccer_epl"},
    "🇪🇸 La Liga (สเปน)":           {"csv": "SP1", "odds_sport": "soccer_spain_la_liga"},
    "🇩🇪 Bundesliga (เยอรมนี)":      {"csv": "D1",  "odds_sport": "soccer_germany_bundesliga"},
    "🇮🇹 Serie A (อิตาลี)":          {"csv": "I1",  "odds_sport": "soccer_italy_serie_a"},
}

SPECIAL_TEAM_MAP = {
    "Manchester City": "Man City", "Manchester United": "Man United",
    "Wolverhampton Wanderers": "Wolves", "Nottingham Forest": "Nott'm Forest",
    "Atletico Madrid": "Ath Madrid", "Athletic Bilbao": "Ath Bilbao",
    "Real Betis": "Betis", "Real Sociedad": "Sociedad", "Celta Vigo": "Celta",
    "Borussia Dortmund": "Dortmund", "Borussia Monchengladbach": "M'gladbach",
    "Bayer Leverkusen": "Leverkusen", "Eintracht Frankfurt": "Ein Frankfurt",
    "AC Milan": "Milan", "Inter Milan": "Inter", "AS Roma": "Roma", "Hellas Verona": "Verona",
}

def match_team_name(api_name, valid_csv_teams):
    if api_name in SPECIAL_TEAM_MAP and SPECIAL_TEAM_MAP[api_name] in valid_csv_teams:
        return SPECIAL_TEAM_MAP[api_name]
    if api_name in valid_csv_teams:
        return api_name
    matches = difflib.get_close_matches(api_name, valid_csv_teams, n=1, cutoff=0.5)
    return matches[0] if matches else api_name

# ==========================================
# 4. โหลดข้อมูล + เทรนโมเดล Calibrated XGBoost
# ==========================================
@st.cache_resource(show_spinner="กำลังโหลดสถิติย้อนหลังและเทรนโมเดล XGBoost...")
def load_and_train(csv_code):
    urls = [
        f"https://www.football-data.co.uk/mmz4281/2425/{csv_code}.csv",
        f"https://www.football-data.co.uk/mmz4281/2526/{csv_code}.csv",
        f"https://www.football-data.co.uk/mmz4281/2627/{csv_code}.csv",
    ]
    dfs = []
    for u in urls:
        try:
            dfs.append(pd.read_csv(u))
        except Exception:
            pass

    df = pd.concat(dfs, ignore_index=True)
    cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HST", "AST"]
    df = df[cols].dropna()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df = df.sort_values("Date").reset_index(drop=True)

    state = {
        "elo": {}, "last_date": {},
        "home_gf": {}, "home_ga": {}, "home_sot": {},
        "away_gf": {}, "away_ga": {}, "away_sot": {},
        "h2h": {}, "elo_history": {}, "form_history": {}
    }
    features = {k: [] for k in [
        "home_elo", "away_elo", "home_rest", "away_rest",
        "home_venue_gf_5", "home_venue_ga_5", "away_venue_gf_5", "away_venue_ga_5",
        "home_venue_sot_5", "away_venue_sot_5", "h2h_home_rate"
    ]}

    K_FACTOR, HOME_ADV, MAX_REST = 30, 65, 14

    for _, row in df.iterrows():
        h, a, curr_date = row["HomeTeam"], row["AwayTeam"], row["Date"]
        h_elo, a_elo = state["elo"].get(h, 1500.0), state["elo"].get(a, 1500.0)
        h_rest = min((curr_date - state["last_date"][h]).days, MAX_REST) if h in state["last_date"] else 7
        a_rest = min((curr_date - state["last_date"][a]).days, MAX_REST) if a in state["last_date"] else 7

        features["home_elo"].append(h_elo)
        features["away_elo"].append(a_elo)
        features["home_rest"].append(h_rest)
        features["away_rest"].append(a_rest)
        features["home_venue_gf_5"].append(np.mean(state["home_gf"].get(h, [1.5])[-5:]))
        features["home_venue_ga_5"].append(np.mean(state["home_ga"].get(h, [1.2])[-5:]))
        features["home_venue_sot_5"].append(np.mean(state["home_sot"].get(h, [5.0])[-5:]))
        features["away_venue_gf_5"].append(np.mean(state["away_gf"].get(a, [1.1])[-5:]))
        features["away_venue_ga_5"].append(np.mean(state["away_ga"].get(a, [1.5])[-5:]))
        features["away_venue_sot_5"].append(np.mean(state["away_sot"].get(a, [4.0])[-5:]))

        h2h_scores = state["h2h"].get((h, a), [])
        features["h2h_home_rate"].append(np.mean(h2h_scores[-5:]) if h2h_scores else 0.5)

        exp_h = 1 / (1 + 10 ** ((a_elo - (h_elo + HOME_ADV)) / 400))
        actual_h = 1.0 if row["FTR"] == "H" else (0.5 if row["FTR"] == "D" else 0.0)

        state["elo"][h] = h_elo + K_FACTOR * (actual_h - exp_h)
        state["elo"][a] = a_elo + K_FACTOR * ((1 - actual_h) - (1 - exp_h))
        state["last_date"][h] = curr_date
        state["last_date"][a] = curr_date

        state["elo_history"].setdefault(h, []).append({"Date": curr_date, "Elo": state["elo"][h]})
        state["elo_history"].setdefault(a, []).append({"Date": curr_date, "Elo": state["elo"][a]})

        res_h = "W" if row["FTR"] == "H" else ("D" if row["FTR"] == "D" else "L")
        res_a = "W" if row["FTR"] == "A" else ("D" if row["FTR"] == "D" else "L")
        state["form_history"].setdefault(h, []).append(res_h)
        state["form_history"].setdefault(a, []).append(res_a)

        state["home_gf"].setdefault(h, []).append(row["FTHG"])
        state["home_ga"].setdefault(h, []).append(row["FTAG"])
        state["home_sot"].setdefault(h, []).append(row["HST"])
        state["away_gf"].setdefault(a, []).append(row["FTAG"])
        state["away_ga"].setdefault(a, []).append(row["FTHG"])
        state["away_sot"].setdefault(a, []).append(row["AST"])
        state["h2h"].setdefault((h, a), []).append(actual_h)
        state["h2h"].setdefault((a, h), []).append(1.0 - actual_h)

    for col, vals in features.items():
        df[col] = vals

    df["elo_diff"] = df["home_elo"] - df["away_elo"]
    df["rest_diff"] = df["home_rest"] - df["away_rest"]
    df["venue_sot_diff"] = df["home_venue_sot_5"] - df["away_venue_sot_5"]

    df_model = df.iloc[100:].reset_index(drop=True)
    feature_cols = [
        "home_elo", "away_elo", "elo_diff", "home_rest", "away_rest", "rest_diff",
        "home_venue_gf_5", "home_venue_ga_5", "away_venue_gf_5", "away_venue_ga_5",
        "home_venue_sot_5", "away_venue_sot_5", "venue_sot_diff", "h2h_home_rate"
    ]

    X = df_model[feature_cols]
    y = LabelEncoder().fit_transform(df_model["FTR"])  # 0='A', 1='D', 2='H'

    split_pt = int(len(X) * 0.8)
    base_model = XGBClassifier(
        objective="multi:softprob", eval_metric="mlogloss",
        n_estimators=150, learning_rate=0.03, max_depth=3,
        min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=2.0, random_state=42
    )
    base_model.fit(X.iloc[:split_pt], y[:split_pt])

    cal_model = make_calibrator(base_model, method="sigmoid")
    cal_model.fit(X.iloc[split_pt:], y[split_pt:])

    teams = sorted(list(state["elo"].keys()))
    last_updated = df["Date"].max().strftime("%Y-%m-%d")
    return cal_model, feature_cols, state, teams, last_updated

def predict_match(model, feature_cols, state, home, away, h_rest=7, a_rest=7):
    h_elo, a_elo = state["elo"].get(home, 1500.0), state["elo"].get(away, 1500.0)
    h_sot = np.mean(state["home_sot"].get(home, [5.0])[-5:])
    a_sot = np.mean(state["away_sot"].get(away, [4.0])[-5:])
    h2h_scores = state["h2h"].get((home, away), [])

    row = pd.DataFrame([{
        "home_elo": h_elo, "away_elo": a_elo, "elo_diff": h_elo - a_elo,
        "home_rest": h_rest, "away_rest": a_rest, "rest_diff": h_rest - a_rest,
        "home_venue_gf_5": np.mean(state["home_gf"].get(home, [1.5])[-5:]),
        "home_venue_ga_5": np.mean(state["home_ga"].get(home, [1.2])[-5:]),
        "away_venue_gf_5": np.mean(state["away_gf"].get(away, [1.1])[-5:]),
        "away_venue_ga_5": np.mean(state["away_ga"].get(away, [1.5])[-5:]),
        "home_venue_sot_5": h_sot, "away_venue_sot_5": a_sot,
        "venue_sot_diff": h_sot - a_sot,
        "h2h_home_rate": np.mean(h2h_scores[-5:]) if h2h_scores else 0.5
    }])[feature_cols]

    prob_a, prob_d, prob_h = model.predict_proba(row)[0]
    return prob_h, prob_d, prob_a, h_elo, a_elo

# ==========================================
# 5. Sidebar & โหลดโมเดลตามลีก
# ==========================================
with st.sidebar:
    st.header("⚙️ ตั้งค่าระบบ")
    selected_league = st.selectbox("🏆 เลือกลีกฟุตบอล", list(LEAGUES.keys()))
    league_cfg = LEAGUES[selected_league]

    ev_threshold = st.slider("เกณฑ์ขั้นต่ำ Value Bet (EV %)", 0, 20, 5) / 100.0
    max_odds_filter = st.slider("จำกัดราคาสูงสุด (Max Odds)", 2.0, 10.0, 5.0, 0.5)

    default_api_key = get_secret("ODDS_API_KEY", "")
    odds_api_key = st.text_input("The Odds API Key (แท็บ 2)", value=default_api_key, type="password")

    if st.button("🔄 รีเฟรชข้อมูลและเทรนใหม่"):
        st.cache_resource.clear()
        st.rerun()

    if APP_PASSWORD:
        st.divider()
        if st.button("🚪 ออกจากระบบ"):
            st.session_state["password_correct"] = False
            st.rerun()

model, feat_cols, state, teams, last_updated = load_and_train(league_cfg["csv"])

st.title(f"⚽ {selected_league} — AI Predictor & Value Bet")
st.caption(f"โมเดล: Calibrated XGBoost (Elo + ฟอร์มเหย้า/เยือน + วันพัก + H2H) | อัปเดตสถิติล่าสุด: {last_updated}")

tab1, tab2, tab3 = st.tabs([
    "🎯 ทำนายคู่เดียว & เช็ก Value Bet",
    "📅 สแกนโปรแกรมนัดถัดไป (API)",
    "📊 อันดับ Elo & กราฟฟอร์มทีม"
])

# ==========================================
# แท็บ 1: ทำนายคู่เดียว
# ==========================================
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        home_team = st.selectbox("ทีมเหย้า (Home)", teams, index=0)
        h_rest = st.slider("จำนวนวันพักเจ้าบ้าน", 2, 14, 7)
    with c2:
        away_team = st.selectbox("ทีมเยือน (Away)", teams, index=1 if len(teams) > 1 else 0)
        a_rest = st.slider("จำนวนวันพักทีมเยือน", 2, 14, 7)

    st.subheader("💰 กรอกราคาต่อรองตลาด (Decimal Odds)")
    o1, o2, o3 = st.columns(3)
    odd_h = o1.number_input("เจ้าบ้านชนะ (H)", min_value=1.01, value=2.00, step=0.05)
    odd_d = o2.number_input("เสมอ (D)", min_value=1.01, value=3.50, step=0.05)
    odd_a = o3.number_input("ทีมเยือนชนะ (A)", min_value=1.01, value=3.80, step=0.05)

    if home_team == away_team:
        st.warning("กรุณาเลือกทีมเหย้าและทีมเยือนให้ต่างกัน")
    else:
        prob_h, prob_d, prob_a, h_elo, a_elo = predict_match(model, feat_cols, state, home_team, away_team, h_rest, a_rest)
        st.divider()

        m1, m2, m3 = st.columns(3)
        m1.metric(f"🏠 {home_team} ชนะ", f"{prob_h*100:.1f}%", f"Fair Odds: {1/prob_h:.2f} | Elo: {h_elo:.0f}")
        m2.metric("🤝 เสมอ", f"{prob_d*100:.1f}%", f"Fair Odds: {1/prob_d:.2f}")
        m3.metric(f"✈️ {away_team} ชนะ", f"{prob_a*100:.1f}%", f"Fair Odds: {1/prob_a:.2f} | Elo: {a_elo:.0f}")

        chart_df = pd.DataFrame({
            "ผลลัพธ์": [f"{home_team} ชนะ", "เสมอ", f"{away_team} ชนะ"],
            "ความน่าจะเป็น (%)": [prob_h * 100, prob_d * 100, prob_a * 100]
        }).set_index("ผลลัพธ์")
        st.bar_chart(chart_df)

        st.subheader("🔥 ผลวิเคราะห์ Value Bet")
        ev_h, ev_d, ev_a = (prob_h * odd_h) - 1, (prob_d * odd_d) - 1, (prob_a * odd_a) - 1
        found = False
        for label, odd, ev in [(f"{home_team} ชนะ (H)", odd_h, ev_h), ("เสมอ (D)", odd_d, ev_d), (f"{away_team} ชนะ (A)", odd_a, ev_a)]:
            if ev >= ev_threshold and odd <= max_odds_filter:
                st.success(f"✅ **VALUE BET:** {label} @ {odd:.2f} | Expected Value (EV) = **+{ev*100:.1f}%**")
                found = True
        if not found:
            st.info(f"➖ ยังไม่พบหน้าที่มี EV เกินเกณฑ์ {ev_threshold*100:.0f}% (EV สูงสุดตอนนี้คือ {max(ev_h, ev_d, ev_a)*100:+.1f}%)")

# ==========================================
# แท็บ 2: สแกน The Odds API
# ==========================================
with tab2:
    st.subheader("📅 สแกนโปรแกรมและราคาตลาดอัตโนมัติ")
    if not odds_api_key:
        st.info("กรุณากรอก **The Odds API Key** ที่แถบด้านซ้าย (สมัครฟรีที่ the-odds-api.com)")
    else:
        if st.button("🚀 ดึงราคาตลาดและสแกน Value Bet", type="primary"):
            try:
                url = f"https://api.the-odds-api.com/v4/sports/{league_cfg['odds_sport']}/odds/"
                params = {"apiKey": odds_api_key, "regions": "uk,eu", "markets": "h2h", "oddsFormat": "decimal"}
                resp = requests.get(url, params=params, timeout=15)
                resp.raise_for_status()
                matches = resp.json()
                remaining = resp.headers.get("x-requests-remaining", "N/A")

                rows = []
                for m in matches:
                    dt = pd.to_datetime(m["commence_time"]).tz_localize(None)
                    h_raw, a_raw = m["home_team"], m["away_team"]
                    h, a = match_team_name(h_raw, teams), match_team_name(a_raw, teams)

                    best_h, best_d, best_a = 0.0, 0.0, 0.0
                    for bk in m.get("bookmakers", []):
                        for mkt in bk.get("markets", []):
                            if mkt["key"] == "h2h":
                                for out in mkt["outcomes"]:
                                    if out["name"] == h_raw: best_h = max(best_h, out["price"])
                                    elif out["name"] == a_raw: best_a = max(best_a, out["price"])
                                    elif out["name"] == "Draw": best_d = max(best_d, out["price"])

                    if best_h == 0 or best_d == 0 or best_a == 0:
                        continue

                    hr = min(max((dt - state["last_date"][h]).days, 2), 14) if h in state["last_date"] else 7
                    ar = min(max((dt - state["last_date"][a]).days, 2), 14) if a in state["last_date"] else 7
                    ph, pd_val, pa, _, _ = predict_match(model, feat_cols, state, h, a, hr, ar)

                    ev_map = {
                        f"Home ({h})": ((ph * best_h) - 1.0, best_h),
                        "Draw": ((pd_val * best_d) - 1.0, best_d),
                        f"Away ({a})": ((pa * best_a) - 1.0, best_a),
                    }
                    best_pick = max(ev_map, key=lambda k: ev_map[k][0])
                    best_ev, pick_odd = ev_map[best_pick]
                    is_value = (best_ev >= ev_threshold) and (pick_odd <= max_odds_filter)

                    rows.append({
                        "วัน-เวลา (UTC)": dt.strftime("%Y-%m-%d %H:%M"),
                        "คู่แข่งขัน": f"{h} vs {a}",
                        "H (%)": round(ph * 100, 1), "D (%)": round(pd_val * 100, 1), "A (%)": round(pa * 100, 1),
                        "Best Odds (H/D/A)": f"{best_h:.2f} / {best_d:.2f} / {best_a:.2f}",
                        "หน้าแนะนำ": best_pick if is_value else "-",
                        "EV สูงสุด (%)": round(best_ev * 100, 1),
                        "สถานะ": "🔥 VALUE BET" if is_value else "ปกติ"
                    })

                if not rows:
                    st.warning("ยังไม่พบโปรแกรมที่เปิดราคาในขณะนี้")
                else:
                    res_df = pd.DataFrame(rows).sort_values("EV สูงสุด (%)", ascending=False)
                    def highlight_value(r):
                        return ["background-color: rgba(16, 185, 129, 0.25); font-weight: bold"] * len(r) if r["สถานะ"] == "🔥 VALUE BET" else [""] * len(r)

                    styled = res_df.style.apply(highlight_value, axis=1).format({
                        "H (%)": "{:.1f}%", "D (%)": "{:.1f}%", "A (%)": "{:.1f}%", "EV สูงสุด (%)": "{:+.1f}%"
                    })
                    value_count = (res_df["สถานะ"] == "🔥 VALUE BET").sum()
                    st.success(f"สแกนทั้งหมด {len(res_df)} คู่ | พบ Value Bet **{value_count}** คู่ (โควตา API คงเหลือ: {remaining})")
                    st.dataframe(styled, use_container_width=True, hide_index=True)

                    csv_bytes = res_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button("⬇️ ดาวน์โหลดผลสแกนเป็น CSV", csv_bytes, f"value_bets_{league_cfg['csv']}.csv", "text/csv")
            except Exception as e:
                st.error(f"ดึงข้อมูลไม่สำเร็จ: {e}")

# ==========================================
# แท็บ 3: อันดับ Elo & กราฟฟอร์ม
# ==========================================
with tab3:
    st.subheader("🏆 ตารางอันดับ Elo Rating ปัจจุบัน")
    icon_map = {"W": "🟢", "D": "🟡", "L": "🔴"}
    elo_rows = []
    for t in teams:
        recent_5 = state["form_history"].get(t, [])[-5:]
        form_str = " ".join(icon_map[r] for r in recent_5) if recent_5 else "-"
        hist = state["elo_history"].get(t, [])
        elo_now = state["elo"].get(t, 1500.0)
        elo_5_ago = hist[-6]["Elo"] if len(hist) >= 6 else (hist[0]["Elo"] if hist else 1500.0)

        elo_rows.append({
            "ทีม": t, "Elo ปัจจุบัน": round(elo_now, 1),
            "แนวโน้ม (5 นัด)": round(elo_now - elo_5_ago, 1),
            "ฟอร์ม 5 นัดหลัง": form_str,
            "ยิงเฉลี่ยในบ้าน": round(np.mean(state["home_gf"].get(t, [0])[-5:]), 2),
            "ยิงเฉลี่ยนอกบ้าน": round(np.mean(state["away_gf"].get(t, [0])[-5:]), 2),
        })

    elo_df = pd.DataFrame(elo_rows).sort_values("Elo ปัจจุบัน", ascending=False).reset_index(drop=True)
    elo_df.index = elo_df.index + 1
    st.dataframe(
        elo_df.style.format({"Elo ปัจจุบัน": "{:.1f}", "แนวโน้ม (5 นัด)": "{:+.1f}", "ยิงเฉลี่ยในบ้าน": "{:.2f}", "ยิงเฉลี่ยนอกบ้าน": "{:.2f}"}),
        use_container_width=True
    )

    st.divider()
    st.subheader("📈 กราฟเปรียบเทียบพัฒนาการค่า Elo ย้อนหลัง")
    selected_teams = st.multiselect("เลือกทีมที่ต้องการเปรียบเทียบ", teams, default=elo_df["ทีม"].head(3).tolist())
    if selected_teams:
        frames = [pd.DataFrame(state["elo_history"][t]).set_index("Date").rename(columns={"Elo": t}) for t in selected_teams if state["elo_history"].get(t)]
        if frames:
            st.line_chart(pd.concat(frames, axis=1).sort_index().ffill(), use_container_width=True)
