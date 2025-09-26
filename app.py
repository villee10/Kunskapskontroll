import streamlit as st, pandas as pd, numpy as np, joblib

bundle = joblib.load("model.joblib")
model = bundle["model"]
pokemon = bundle["pokemon_df"]

FEATURES = ["HP","Attack","Defense","Sp_Atk","Sp_Def","Speed","Generation","Legendary"]
FEATURE_COLS = [f"{f}_diff" for f in FEATURES]

# Hitta kolumnnamn för Type 1/Type 2 (med eller utan underscore)
TYPE1 = "Type 1" if "Type 1" in pokemon.columns else "Type_1"
TYPE2 = "Type 2" if "Type 2" in pokemon.columns else "Type_2"

def build_features(name1, name2):
    p1 = pokemon.loc[pokemon["Name"]==name1].iloc[0]
    p2 = pokemon.loc[pokemon["Name"]==name2].iloc[0]
    def to_num(v):
        if isinstance(v, (bool, np.bool_)): return int(v)
        if isinstance(v, str):
            if v.lower()=="true": return 1.0
            if v.lower()=="false": return 0.0
        return float(v)
    diffs = [to_num(p1[f]) - to_num(p2[f]) for f in FEATURES]
    return pd.DataFrame([diffs], columns=FEATURE_COLS)

st.title("Pokémon Battle Predictor")

# Lista Pokémon-namn (säkra strängar)
names = sorted(pokemon["Name"].dropna().astype(str).unique())

c1, c2 = st.columns(2)
name1 = c1.selectbox("First Pokémon", names, index=names.index("Pikachu") if "Pikachu" in names else 0)
name2 = c2.selectbox("Second Pokémon", names, index=names.index("Bulbasaur") if "Bulbasaur" in names else 1)

# Visa typ-info under valen
p1 = pokemon[pokemon["Name"] == name1].iloc[0]
p2 = pokemon[pokemon["Name"] == name2].iloc[0]
c1.write(f"**{name1}** – Type: {p1[TYPE1]}" + (f"/{p1[TYPE2]}" if pd.notna(p1[TYPE2]) else ""))
c2.write(f"**{name2}** – Type: {p2[TYPE1]}" + (f"/{p2[TYPE2]}" if pd.notna(p2[TYPE2]) else ""))

st.divider()

# Predict-knapp
if name1 == name2:
    st.warning("Välj två olika Pokémon.")
elif st.button("Predict"):
    X_pred = build_features(name1, name2)
    pred = model.predict(X_pred)[0]
    winner = name1 if pred == 1 else name2
    st.subheader(f"Vinnare: {winner}")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_pred)[0]
        conf = proba[1] if pred == 1 else proba[0]
        st.caption(f"Confidence: {conf:.1%}")




