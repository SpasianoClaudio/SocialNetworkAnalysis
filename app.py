import streamlit as st
import pandas as pd
from neo4j import GraphDatabase
from scipy.spatial.distance import jensenshannon
import numpy as np
import matplotlib.pyplot as plt
import os
import re 
from groq import Groq

# ---- LABELS ----
SENTIMENT_LABELS = ["negative", "neutral", "positive"]
EMOTION_LABELS = ["anger", "joy", "sadness"]  
STANCE_LABELS = ["favour", "neutral", "against"]


# ---- Connessione a Neo4j ----
st.sidebar.title("Connessione Neo4j")
bolt_uri = st.sidebar.text_input("Bolt URI", "bolt://localhost:7687", key="bolt_uri")
user = st.sidebar.text_input("Username", "neo4j", key="user_sidebar")
password = st.sidebar.text_input("Password", type="password", key="pw_sidebar")

@st.cache_resource
def get_driver(uri, user, password):
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as session:
            session.run("RETURN 1")
        return driver
    except Exception as e:
        st.error(f"Errore di connessione: {e}")
        return None
    

def get_all_topic_labels(driver):
    with driver.session() as session:
        result = session.run("""
            MATCH (p:Post)
            WHERE p.topic_label IS NOT NULL
            RETURN DISTINCT p.topic_label AS topic
            ORDER BY topic
        """)
        topics = [str(r["topic"]) for r in result if r["topic"] is not None]
    return topics

driver = get_driver(bolt_uri, user, password)
TOPIC_LABELS = get_all_topic_labels(driver) if driver is not None else []


# ---- Funzioni helper ----
def parse_dates_from_user_window(user_window):
    parts = user_window.split('_')
    if len(parts) >= 3:
        start_date = parts[-2]
        end_date = parts[-1]
        return start_date, end_date
    else:
        return None, None

def get_user_windows(driver, exclude_da_escludere=True):
    with driver.session() as session:
        query = """
            MATCH (u:User)
            WHERE $exclude = false OR (u.DaEscludere IS NULL OR u.DaEscludere = false)
            RETURN u.user_window AS user_window, u.author AS author, 
                   u.manual_embedding_str AS manual_embedding_str, 
                   u.bert_embedding_str AS bert_embedding_str
        """
        result = session.run(query, {"exclude": exclude_da_escludere})
        return pd.DataFrame([r.data() for r in result])


def get_post_toxicities(driver, user_window):
    with driver.session() as session:
        result = session.run("""
            MATCH (u:User {user_window: $user_window})-[:WROTE]->(p:Post)
            RETURN p.toxicity_score AS toxicity
        """, {"user_window": user_window})
        tox = [r["toxicity"] for r in result if r["toxicity"] is not None]
        return np.array(tox)

def get_post_label_distribution(driver, user_window, label_field, label_vocab):
    with driver.session() as session:
        result = session.run(f"""
            MATCH (u:User {{user_window: $user_window}})-[:WROTE]->(p:Post)
            RETURN p.{label_field} AS label, count(*) AS freq
        """, {"user_window": user_window})
        label2freq = {k: 0 for k in label_vocab}
        for r in result:
            if r["label"] in label_vocab:
                label2freq[r["label"]] += r["freq"]
        total = sum(label2freq.values())
        if total == 0:
            return np.zeros(len(label_vocab))
        return np.array([label2freq[k] / total for k in label_vocab])

def get_post_topic_distribution(driver, user_window, topic_labels):
    """Restituisce la distribuzione normalizzata dei topic_label in una finestra."""
    with driver.session() as session:
        result = session.run("""
            MATCH (u:User {user_window: $user_window})-[:WROTE]->(p:Post)
            RETURN p.topic_label AS topic, count(*) AS freq
        """, {"user_window": user_window})
        topic2freq = {k: 0 for k in topic_labels}
        for r in result:
            if r["topic"] is not None and str(r["topic"]) in topic_labels:
                topic2freq[str(r["topic"])] += r["freq"]
        total = sum(topic2freq.values())
        if total == 0:
            return np.zeros(len(topic_labels))
        return np.array([topic2freq[k] / total for k in topic_labels])

def get_stance_distribution_for_topic(driver, user_window, topic, stance_labels=["favour","neutral","against"]):
    """Distribuzione stance solo per un topic specifico in una finestra."""
    with driver.session() as session:
        result = session.run("""
            MATCH (u:User {user_window: $user_window})-[:WROTE]->(p:Post)
            WHERE p.topic_label = $topic
            RETURN p.predicted_stance AS stance, count(*) AS freq
        """, {"user_window": user_window, "topic": topic})
        stance2freq = {k: 0 for k in stance_labels}
        for r in result:
            if r["stance"] in stance_labels:
                stance2freq[r["stance"]] += r["freq"]
        total = sum(stance2freq.values())
        if total == 0:
            return np.zeros(len(stance_labels))
        return np.array([stance2freq[k] / total for k in stance_labels])

def get_stance_drift_on_shared_topics(driver, win1, win2, topic_labels):
    """
    Calcola il drift di stance SOLO sui topic che compaiono in entrambe le finestre.
    Restituisce una lista di tuple: (topic, js_stance)
    """
    with driver.session() as session:
        # Trova topic condivisi
        result1 = session.run("""
            MATCH (u:User {user_window: $user_window})-[:WROTE]->(p:Post)
            RETURN DISTINCT p.topic_label AS topic
        """, {"user_window": win1})
        topics1 = set(str(r["topic"]) for r in result1 if r["topic"] is not None)

        result2 = session.run("""
            MATCH (u:User {user_window: $user_window})-[:WROTE]->(p:Post)
            RETURN DISTINCT p.topic_label AS topic
        """, {"user_window": win2})
        topics2 = set(str(r["topic"]) for r in result2 if r["topic"] is not None)

        shared_topics = topics1 & topics2

        # Calcola stance drift per ogni topic condiviso
        stance_drifts = []
        for topic in shared_topics:
            dist1 = get_stance_distribution_for_topic(driver, win1, topic)
            dist2 = get_stance_distribution_for_topic(driver, win2, topic)
            if np.sum(dist1) > 0 and np.sum(dist2) > 0:
                js = jensenshannon(dist1, dist2)
                stance_drifts.append((topic, js))
        return stance_drifts

def plot_label_distributions(windows, dists, label_names, title):
    fig, ax = plt.subplots()
    bar_width = 0.15
    x = np.arange(len(label_names))
    for idx, (w, dist) in enumerate(zip(windows, dists)):
        ax.bar(x + idx * bar_width, dist, bar_width, label=w)
    ax.set_xticks(x + bar_width * (len(windows) - 1) / 2)
    ax.set_xticklabels(label_names)
    ax.set_ylabel('Frequenza relativa')
    ax.set_title(title)
    ax.legend()
    st.pyplot(fig)

def get_window_summary(driver):
    with driver.session() as session:
        result = session.run("""
            MATCH (u:User)
            WHERE u.DaEscludere IS NULL OR u.DaEscludere = false
            OPTIONAL MATCH (u)-[:WROTE]->(p:Post)
            RETURN 
                u.author AS author, 
                u.user_window AS user_window,
                u.manual_embedding_descr AS manual_embedding_descr,
                p.id AS id,
                p.topic_label AS topic,
                p.main_entity AS entity,
                p.predicted_stance AS stance,
                p.sentiment_roberta AS sentiment,
                p.emotion AS emotion,
                p.toxicity_score AS toxicity,
                p.publish_date AS publish_date
        """)
        data = []
        for r in result:
            if r["id"] is not None:
                try:
                    post_date = pd.to_datetime(float(r["publish_date"]), unit="ms")
                    post_date_str = post_date.strftime("%Y-%m-%d")
                except:
                    post_date = None
                    post_date_str = ""
                data.append({
                    "author": r["author"],
                    "user_window": r["user_window"],
                    "manual_embedding_descr": r.get("manual_embedding_descr", None),
                    "id": r["id"],
                    "topic": r["topic"],
                    "entity": r["entity"],
                    "stance": r["stance"],
                    "sentiment": r["sentiment"],
                    "emotion": r["emotion"],
                    "toxicity": r["toxicity"],
                    "publish_date": post_date_str,
                    "publish_date_obj": post_date
                })
        df = pd.DataFrame(data)
        if df.empty:
            df["num_posts"] = 0
            df["inizio"] = ""
            df["fine"] = ""
            return df
        num_posts_per_window = (
            df.groupby(['author', 'user_window'])['id']
            .count()
            .reset_index()
            .rename(columns={'id': 'num_posts'})
        )
        min_date_per_window = (
            df.groupby(['author', 'user_window'])['publish_date_obj']
            .min()
            .reset_index()
            .rename(columns={'publish_date_obj': 'inizio_obj'})
        )
        max_date_per_window = (
            df.groupby(['author', 'user_window'])['publish_date_obj']
            .max()
            .reset_index()
            .rename(columns={'publish_date_obj': 'fine_obj'})
        )
        df = df.merge(num_posts_per_window, on=['author', 'user_window'], how="left")
        df = df.merge(min_date_per_window, on=['author', 'user_window'], how="left")
        df = df.merge(max_date_per_window, on=['author', 'user_window'], how="left")
        df['inizio'] = df['inizio_obj'].dt.strftime('%Y-%m-%d')
        df['fine'] = df['fine_obj'].dt.strftime('%Y-%m-%d')
        df = df.drop(columns=['publish_date_obj', 'inizio_obj', 'fine_obj'])
        # Ordina per autore e finestra (supponendo che user_window sia in formato che rispetta l'ordine temporale)
        df = df.sort_values(["author", "user_window"])
        return df


st.markdown("""
# Benvenuti in **GraphDriftLab** 👋

Dashboard per l’**analisi, rilevazione e simulazione del drift** (cambiamento) degli utenti su un grafo Neo4j.

**Cosa puoi fare:**
- **Analisi e visualizzazione del drift stilometrico:**  
  Confronta come cambia lo stile di scrittura degli utenti tra diverse finestre temporali, usando:
    - **Embedding manuale**: vettore di metriche personalizzate (es. lunghezza media frase, rapporto MAIUSCOLE, uso di slang, emoji, punteggiatura ecc.)
    - **BERT embedding**  
    - **Distribuzione della tossicità**


- **Analisi del drift tematico:**  
  Analizza come cambiano le opinioni e gli argomenti trattati dagli utenti (sentiment, emozioni, stance) tra diverse finestre.

- **Grafici delle distribuzioni:**  
  Visualizza e confronta facilmente le distribuzioni di tutte le metriche tra finestre utente.

- **Salvataggio/Cancellazione del drift su grafo:**  
  Scrivi (o cancella) relazioni di evoluzione tra finestre (`EVOLVES_TO_STYLO` e `EVOLVES_TO_THEME`) direttamente sul grafo.

- **Scrittura/Cancellazione descrizione stilometrica:**  
  Salva o rimuovi la **descrizione testuale** dello stile direttamente sulle finestre utente nel grafo.  
  Questa descrizione viene usata anche dalle simulazioni LLM per produrre risposte più realistiche.

- **Marcare finestre da escludere:**  
  Identifica e marca automaticamente come “DaEscludere” le finestre non informative (stabili o isolate) che non mostrano cambiamenti significativi, così da non includerle nelle analisi o nelle simulazioni.

- **Analisi descrittiva dello stile di scrittura:**  
  Analizza l’**embedding manuale** di una finestra utente (costruito su metriche come lunghezza delle frasi, tasso di parole slang, densità di emoji, punteggiatura ecc.),  
  e genera automaticamente una **descrizione testuale** dello stile di scrittura (ad es: “Scrittura breve e diretta, uso frequente di domande, molti emoji, stile informale...”).  
  Puoi **salvare questa descrizione stilometrica direttamente sul grafo** nella proprietà della finestra, così da poterla riutilizzare nelle simulazioni.
            
- **Simulazione utente tramite LLM:**  
  Genera risposte realistiche simulando la personalità e i comportamenti degli utenti nelle diverse finestre temporali.  
  **La descrizione stilometrica generata dall’embedding manuale viene utilizzata dal LLM** per arricchire la simulazione con dettagli personalizzati sullo stile di scrittura.

Trovi tutti i comandi e le azioni sulla **barra laterale destra**!
---
""")

with st.expander("Guida ai pulsanti e sezioni", expanded=False):
    st.markdown("""
- **Analisi drift per utente**  
  Analizza il cambiamento di stile o di tematiche tra le diverse finestre temporali di un singolo utente.  
  Scegli tra drift **stilometrico** (scrittura/embedding) o **tematico** (opinioni, emozioni, stance).

- **Analisi drift globale**  
  Analizza il drift tra tutte le finestre temporali di tutti gli utenti presenti, scegliendo tra drift stilometrico o tematico.

- **Scrivi drift stilometrico su grafo**  
  Crea nel grafo le relazioni di evoluzione (`EVOLVES_TO_STYLO`) tra finestre adiacenti dove il drift stilometrico supera le soglie impostate con le slider.

- **Cancella drift stilometrico dal grafo**  
  Elimina tutte le relazioni di tipo `EVOLVES_TO_STYLO` dal grafo.

- **Scrivi drift tematico su grafo**  
  Crea le relazioni di evoluzione (`EVOLVES_TO_THEME`) tra finestre dove il drift tematico (sentiment, emotion, stance, topic) supera le soglie impostate.

- **Cancella drift tematico dal grafo**  
  Elimina tutte le relazioni di tipo `EVOLVES_TO_THEME` dal grafo.

- **Marca finestre isolate come DaEscludere**  
  Marca come “DaEscludere” le finestre **non informative** (ad esempio, finestre stabili non coinvolte in cambiamenti, o finestre intermedie non collegate da relazioni di drift).  
  Le finestre marcate saranno escluse da tabelle, analisi e simulazioni.

- **Ripristina tutte le finestre (rimuovi DaEscludere)**  
  Rimuove la marcatura “DaEscludere” da tutte le finestre e le riporta nelle analisi.

- **Analisi stile embedding manuale**  
  Visualizza per ciascuna finestra utente l’**embedding manuale** dello stile di scrittura  
  e **genera automaticamente una descrizione testuale dello stile** (ad esempio: "Stile molto sintetico, molte domande e uso frequente di emoji...").  
  Puoi **scrivere questa descrizione** sul grafo come proprietà e **cancellarla** se necessario.  
  Questa descrizione potrà essere usata anche nelle simulazioni con LLM!
                
- **Simula utente**  
  Chatta con una simulazione dell’utente selezionato, basata sulle metriche, sui post e sulla **descrizione testuale dello stile** se disponibile.
""")

# ---- Sidebar aggiornata ----
st.sidebar.title("Navigazione")
section = st.sidebar.radio(
    "Scegli sezione:",
    [
        "Analisi drift per utente",
        "Analisi drift globale",
        "Analisi stile embedding",    
        "Simula utente"
    ]
)

drift_type = None
if section in ["Analisi drift per utente", "Analisi drift globale"]:
    drift_type = st.sidebar.radio(
        "Tipo di drift:",
        ["Stilometrico", "Tematico"]
    )

# Azioni drift stilometrico
st.sidebar.markdown("**Azioni drift stilometrico**")
write_stylo_drift = st.sidebar.button("Scrivi drift stilometrico su grafo")
if write_stylo_drift and driver is not None:
    st.info("Scrivo relazioni EVOLVES_TO_STYLO nel grafo solo sopra soglia!")
    js_threshold = st.session_state.get("slider_js_stylo", 0.3)
    eucl_man_threshold = st.session_state.get("slider_man_stylo", 20.0)
    eucl_bert_threshold = st.session_state.get("slider_bert_stylo", 20.0)

    drift_data = []
    df = get_user_windows(driver, exclude_da_escludere=True)
    for author in df["author"].unique():
        user_windows = df[df["author"] == author]["user_window"].tolist()
        windows_con_date = []
        for win in user_windows:
            start, end = parse_dates_from_user_window(win)
            if start is not None and start != '':
                windows_con_date.append((win, start))
        if len(windows_con_date) < 2:
            continue
        windows_con_date.sort(key=lambda x: x[1])
        for i in range(len(windows_con_date)-1):
            win1 = windows_con_date[i][0]
            win2 = windows_con_date[i+1][0]
            tox1 = get_post_toxicities(driver, win1)
            tox2 = get_post_toxicities(driver, win2)
            if len(tox1) >= 2 and len(tox2) >= 2:
                hist1, bins = np.histogram(tox1, bins=20, range=(0,1), density=True)
                hist2, _ = np.histogram(tox2, bins=bins, density=True)
                js = jensenshannon(hist1, hist2)
            else:
                js = np.nan
            try:
                emb1 = np.array(eval(df[df["user_window"]==win1]["manual_embedding_str"].values[0]))
                emb2 = np.array(eval(df[df["user_window"]==win2]["manual_embedding_str"].values[0]))
                dist_man = np.linalg.norm(emb1-emb2)
            except:
                dist_man = np.nan
            try:
                emb1b = np.array(eval(df[df["user_window"]==win1]["bert_embedding_str"].values[0]))
                emb2b = np.array(eval(df[df["user_window"]==win2]["bert_embedding_str"].values[0]))
                dist_bert = np.linalg.norm(emb1b-emb2b)
            except:
                dist_bert = np.nan
            drift_data.append({
                "window1": win1,
                "window2": win2,
                "js_toxicity": js,
                "dist_manual": dist_man,
                "dist_bert": dist_bert
            })
    drift_df = pd.DataFrame(drift_data)
    sopra_almeno_una = drift_df[
        (drift_df['js_toxicity'] > js_threshold) |
        (drift_df['dist_manual'] > eucl_man_threshold) |
        (drift_df['dist_bert'] > eucl_bert_threshold)
    ]

    with driver.session() as session:
        count = 0
        for row in sopra_almeno_una.itertuples():
            session.run("""
                MATCH (u1:User {user_window: $win1}), (u2:User {user_window: $win2})
                MERGE (u1)-[d:EVOLVES_TO_STYLO]->(u2)
                SET d.js_toxicity = $js, d.dist_manual = $dm, d.dist_bert = $db, d.timestamp = timestamp()
            """, {
                "win1": row.window1,
                "win2": row.window2,
                "js": float(getattr(row, "js_toxicity", 0)),
                "dm": float(getattr(row, "dist_manual", 0)),
                "db": float(getattr(row, "dist_bert", 0)),
            })
            count += 1
        st.success(f"Scritte {count} relazioni EVOLVES_TO_STYLO.")

delete_stylo_drift = st.sidebar.button("Cancella drift stilometrico dal grafo")
if delete_stylo_drift and driver is not None:
    with driver.session() as session:
        result = session.run("""
            MATCH ()-[r:EVOLVES_TO_STYLO]->()
            DELETE r
        """)
    st.success("Tutte le relazioni EVOLVES_TO_STYLO cancellate dal grafo!")

# Azioni drift tematico
st.sidebar.markdown("**Azioni drift tematico**")
write_thematic_drift = st.sidebar.button("Scrivi drift tematico su grafo")
if write_thematic_drift and driver is not None:
    st.info("Scrivo relazioni EVOLVES_TO_THEME nel grafo solo sopra soglia!")
    js_sent_threshold = st.session_state.get("slider_js_sent", 0.3)
    js_emo_threshold = st.session_state.get("slider_js_emo", 0.3)
    js_topic_threshold = st.session_state.get("slider_js_topic", 0.3)

    drift_data = []
    df = get_user_windows(driver, exclude_da_escludere=True)
    for author in df["author"].unique():
        user_windows = df[df["author"] == author]["user_window"].tolist()
        windows_con_date = []
        for win in user_windows:
            start, end = parse_dates_from_user_window(win)
            if start is not None and start != '':
                windows_con_date.append((win, start))
        if len(windows_con_date) < 2:
            continue
        windows_con_date.sort(key=lambda x: x[1])
        for i in range(len(windows_con_date)-1):
            win1 = windows_con_date[i][0]
            win2 = windows_con_date[i+1][0]
            sentiment_dist1 = get_post_label_distribution(driver, win1, "sentiment_roberta", SENTIMENT_LABELS)
            sentiment_dist2 = get_post_label_distribution(driver, win2, "sentiment_roberta", SENTIMENT_LABELS)
            emotion_dist1 = get_post_label_distribution(driver, win1, "emotion", EMOTION_LABELS)
            emotion_dist2 = get_post_label_distribution(driver, win2, "emotion", EMOTION_LABELS)
            topic_dist1 = get_post_topic_distribution(driver, win1, TOPIC_LABELS)
            topic_dist2 = get_post_topic_distribution(driver, win2, TOPIC_LABELS)
            dist_sent = jensenshannon(sentiment_dist1, sentiment_dist2)
            dist_emo = jensenshannon(emotion_dist1, emotion_dist2)
            dist_topic = jensenshannon(topic_dist1, topic_dist2)
            drift_data.append({
                "window1": win1,
                "window2": win2,
                "js_sentiment": dist_sent,
                "js_emotion": dist_emo,
                "js_topic": dist_topic
            })
    drift_df = pd.DataFrame(drift_data)
    sopra_almeno_una = drift_df[
        (drift_df['js_sentiment'] > js_sent_threshold) |
        (drift_df['js_emotion'] > js_emo_threshold) |
        (drift_df['js_topic'] > js_topic_threshold)
    ]

    with driver.session() as session:
        count = 0
        for row in sopra_almeno_una.itertuples():
            session.run("""
                MATCH (u1:User {user_window: $win1}), (u2:User {user_window: $win2})
                MERGE (u1)-[d:EVOLVES_TO_THEME]->(u2)
                SET d.js_sentiment = $jsent, d.js_emotion = $jemo, d.js_topic = $jtopic, d.timestamp = timestamp()
            """, {
                "win1": row.window1,
                "win2": row.window2,
                "jsent": float(getattr(row, "js_sentiment", 0)),
                "jemo": float(getattr(row, "js_emotion", 0)),
                "jtopic": float(getattr(row, "js_topic", 0)),
            })
            count += 1
        st.success(f"Scritte {count} relazioni EVOLVES_TO_THEME.")

delete_thematic_drift = st.sidebar.button("Cancella drift tematico dal grafo")
if delete_thematic_drift and driver is not None:
    with driver.session() as session:
        result = session.run("""
            MATCH ()-[r:EVOLVES_TO_THEME]->()
            DELETE r
        """)
    st.success("Tutte le relazioni EVOLVES_TO_THEME cancellate dal grafo!")


st.sidebar.markdown("---")
mark_isolated = st.sidebar.button("⚠️ Marca finestre isolate come DaEscludere")

if mark_isolated and driver is not None:
    with driver.session() as session:
        # 1. Rimuovi tutte le marcature precedenti
        session.run("""
            MATCH (u:User)
            REMOVE u.DaEscludere
        """)

        # 2. Marca con property Keep tutte le finestre coinvolte in EVOLVES_TO
        session.run("""
            MATCH (u:User)
            WHERE (u)-[:EVOLVES_TO_STYLO|EVOLVES_TO_THEME]-()
            SET u.Keep = true
        """)

        # 3. Per utenti con >1 finestra che NON hanno NESSUNA finestra coinvolta in relazioni, tieni solo la più recente
        session.run("""
            MATCH (u:User)
            WITH u.author AS author, collect(u) AS finestre, count(u) AS n
            WHERE n > 1
            WITH author, finestre, [f IN finestre WHERE f.Keep IS NOT NULL] AS keeps
            WHERE size(keeps) = 0  // nessuna delle finestre è coinvolta in relazione
            UNWIND finestre AS f
            WITH author, f
            ORDER BY f.user_window DESC
            WITH author, collect(f) AS ord
            WITH author, ord[0] AS last_one, ord[1..] AS to_exclude
            SET last_one.Keep = true
            WITH to_exclude
            UNWIND to_exclude AS f_ex
            SET f_ex.DaEscludere = true
        """)

        # 4. Marca tutte le finestre non coinvolte (NON keep), NON last_one, e utenti con >1 finestra
        session.run("""
            MATCH (u:User)
            WHERE (u.Keep IS NULL OR u.Keep = false) AND (u.DaEscludere IS NULL OR u.DaEscludere = false)
            SET u.DaEscludere = true
        """)

        # 5. Pulisci la property Keep
        session.run("""
            MATCH (u:User)
            REMOVE u.Keep
        """)
    st.sidebar.success("Finestre isolate/intermedie marcate come DaEscludere tramite property!")

if st.sidebar.button("Ripristina tutte le finestre (rimuovi DaEscludere)"):
    with driver.session() as session:
        session.run("""
            MATCH (u:User)
            REMOVE u.DaEscludere
        """)
    st.sidebar.success("Tutte le finestre ripristinate!")



if section == "Analisi drift per utente":
    st.header("Analisi drift per utente")
    if drift_type == "Stilometrico":
        if driver is not None:
            df = get_user_windows(driver, exclude_da_escludere=True)
            if df.empty:
                st.warning("Nessun nodo User trovato nel database.")
            else:
                st.subheader("Tabella utenti e finestre temporali (puoi copiare l'ID utente/author)")
                st.dataframe(df)
                author_copied = st.text_input("Copia/incolla l'ID utente (author) dalla tabella sopra")
                if author_copied.strip() != "":
                    windows = df[df["author"] == author_copied.strip()]["user_window"].tolist()
                    if len(windows) == 0:
                        st.warning("Nessuna finestra trovata per questo utente. Controlla che l'ID sia corretto.")
                    else:
                        selected_windows = st.multiselect("Seleziona una o più finestre temporali", windows)
                        if st.button("Analizza Drift sulle finestre selezionate"):
                            if len(selected_windows) < 2:
                                st.warning("Seleziona almeno due finestre per un confronto significativo!")
                            else:
                                fig, ax = plt.subplots()
                                all_hist = []
                                bins = None
                                available_labels = []
                                manual_embeddings = []
                                bert_embeddings = []
                                for win in selected_windows:
                                    tox = get_post_toxicities(driver, win)
                                    if len(tox) >= 2:
                                        hist, bins = np.histogram(tox, bins=20, range=(0,1), density=True)
                                        bin_centers = (bins[:-1] + bins[1:]) / 2
                                        ax.plot(bin_centers, hist, label=f'{win}')
                                        all_hist.append(hist)
                                        available_labels.append(win)
                                        me = df[df["user_window"] == win]["manual_embedding_str"].values[0]
                                        manual_embeddings.append(np.array(eval(me)))
                                        be = df[df["user_window"] == win]["bert_embedding_str"].values[0]
                                        bert_embeddings.append(np.array(eval(be)))
                                    else:
                                        st.info(f'Non abbastanza post nella finestra {win} per stimare la distribuzione.')
                                ax.set_xlabel('Toxicity score')
                                ax.set_ylabel('Density')
                                ax.legend()
                                st.pyplot(fig)
                                if len(all_hist) > 1:
                                    st.subheader("Jensen-Shannon Divergence tra finestre")
                                    js_matrix = np.zeros((len(all_hist), len(all_hist)))
                                    eucl_manual = np.zeros((len(all_hist), len(all_hist)))
                                    eucl_bert = np.zeros((len(all_hist), len(all_hist)))
                                    for i in range(len(all_hist)):
                                        for j in range(len(all_hist)):
                                            if i < j:
                                                js = jensenshannon(all_hist[i], all_hist[j])
                                                js_matrix[i, j] = js
                                                eucl_manual[i, j] = np.linalg.norm(manual_embeddings[i]-manual_embeddings[j])
                                                eucl_bert[i, j] = np.linalg.norm(bert_embeddings[i]-bert_embeddings[j])
                                    js_df = pd.DataFrame(js_matrix, columns=available_labels, index=available_labels)
                                    eucl_man_df = pd.DataFrame(eucl_manual, columns=available_labels, index=available_labels)
                                    eucl_bert_df = pd.DataFrame(eucl_bert, columns=available_labels, index=available_labels)
                                    st.dataframe(js_df)
                                    st.subheader("Distanza euclidea embedding MANUAL tra finestre")
                                    st.dataframe(eucl_man_df)
                                    st.subheader("Distanza euclidea embedding BERT tra finestre")
                                    st.dataframe(eucl_bert_df)
        else:
            st.warning("Immetti i dati di connessione nella sidebar e verifica che il database sia attivo.")

    elif drift_type == "Tematico":
        st.header("Analisi drift tematico per utente")
        if driver is not None:
            df = get_user_windows(driver, exclude_da_escludere=True)
            if df.empty:
                st.warning("Nessun nodo User trovato nel database.")
            else:
                st.subheader("Tabella utenti e finestre temporali (puoi copiare l'ID utente/author)")
                st.dataframe(df)
                author_copied = st.text_input("Copia/incolla l'ID utente (author) dalla tabella sopra")
                if author_copied.strip() != "":
                    windows = df[df["author"] == author_copied.strip()]["user_window"].tolist()
                    if len(windows) == 0:
                        st.warning("Nessuna finestra trovata per questo utente. Controlla che l'ID sia corretto.")
                    else:
                        selected_windows = st.multiselect("Seleziona una o più finestre temporali", windows)
                        if st.button("Analizza Drift Tematico sulle finestre selezionate"):
                            if len(selected_windows) < 2:
                                st.warning("Seleziona almeno due finestre per un confronto significativo!")
                            else:
                                # GRAFICI DISTRIBUZIONI
                                sentiment_dists = []
                                emotion_dists = []
                                topic_dists = []
                                for win in selected_windows:
                                    sentiment_dists.append(
                                        get_post_label_distribution(driver, win, "sentiment_roberta", SENTIMENT_LABELS)
                                    )
                                    emotion_dists.append(
                                        get_post_label_distribution(driver, win, "emotion", EMOTION_LABELS)
                                    )
                                    topic_dists.append(
                                        get_post_topic_distribution(driver, win, TOPIC_LABELS)
                                    )
                                st.subheader("Distribuzioni Sentiment tra finestre")
                                plot_label_distributions(selected_windows, sentiment_dists, SENTIMENT_LABELS, "Distribuzione Sentiment")
                                st.subheader("Distribuzioni Emotion tra finestre")
                                plot_label_distributions(selected_windows, emotion_dists, EMOTION_LABELS, "Distribuzione Emotion")
                                st.subheader("Distribuzioni Topic tra finestre")
                                plot_label_distributions(selected_windows, topic_dists, TOPIC_LABELS, "Distribuzione Topic")
                                # CALCOLO DRIFT
                                drift_data = []
                                stance_topic_data = []
                                for i in range(len(selected_windows)-1):
                                    win1 = selected_windows[i]
                                    win2 = selected_windows[i+1]
                                    dist_sent = jensenshannon(
                                        sentiment_dists[i], sentiment_dists[i+1]
                                    )
                                    dist_emo = jensenshannon(
                                        emotion_dists[i], emotion_dists[i+1]
                                    )
                                    dist_topic = jensenshannon(
                                        topic_dists[i], topic_dists[i+1]
                                    )
                                    drift_data.append({
                                        "window1": win1,
                                        "window2": win2,
                                        "js_sentiment": dist_sent,
                                        "js_emotion": dist_emo,
                                        "js_topic": dist_topic
                                    })
                                    stance_js = get_stance_drift_on_shared_topics(driver, win1, win2, TOPIC_LABELS)
                                    for topic, js in stance_js:
                                        stance_topic_data.append({
                                            "window1": win1,
                                            "window2": win2,
                                            "topic": topic,
                                            "js_stance": js
                                        })
                                drift_df = pd.DataFrame(drift_data)
                                st.dataframe(drift_df)
                                if stance_topic_data:
                                    st.subheader("Drift stance su topic condivisi tra finestre")
                                    st.dataframe(pd.DataFrame(stance_topic_data))
        else:
            st.warning("Immetti i dati di connessione nella sidebar e verifica che il database sia attivo.")

elif section == "Analisi drift globale":
    st.header("Analisi drift globale")
    if drift_type == "Stilometrico":
        if driver is not None:
            df = get_user_windows(driver, exclude_da_escludere=True)
            if not df.empty:
                st.info("Calcola il drift tra tutte le finestre adiacenti (temporali) per ogni utente e mostra la distribuzione globale delle metriche.")
                drift_data = []
                for author in df["author"].unique():
                    user_windows = df[df["author"] == author]["user_window"].tolist()
                    windows_con_date = []
                    skipped_windows = []
                    for win in user_windows:
                        start, end = parse_dates_from_user_window(win)
                        if start is not None and start != '':
                            windows_con_date.append((win, start))
                        else:
                            skipped_windows.append(win)
                    if len(windows_con_date) < 2:
                        continue
                    windows_con_date.sort(key=lambda x: x[1])
                    for i in range(len(windows_con_date)-1):
                        win1 = windows_con_date[i][0]
                        win2 = windows_con_date[i+1][0]
                        tox1 = get_post_toxicities(driver, win1)
                        tox2 = get_post_toxicities(driver, win2)
                        if len(tox1) >= 2 and len(tox2) >= 2:
                            hist1, bins = np.histogram(tox1, bins=20, range=(0,1), density=True)
                            hist2, _ = np.histogram(tox2, bins=bins, density=True)
                            js = jensenshannon(hist1, hist2)
                        else:
                            js = np.nan
                        try:
                            emb1 = np.array(eval(df[df["user_window"]==win1]["manual_embedding_str"].values[0]))
                            emb2 = np.array(eval(df[df["user_window"]==win2]["manual_embedding_str"].values[0]))
                            dist_man = np.linalg.norm(emb1-emb2)
                        except:
                            dist_man = np.nan
                        try:
                            emb1b = np.array(eval(df[df["user_window"]==win1]["bert_embedding_str"].values[0]))
                            emb2b = np.array(eval(df[df["user_window"]==win2]["bert_embedding_str"].values[0]))
                            dist_bert = np.linalg.norm(emb1b-emb2b)
                        except:
                            dist_bert = np.nan
                        drift_data.append({
                            "author": author,
                            "window1": win1,
                            "window2": win2,
                            "js_toxicity": js,
                            "dist_manual": dist_man,
                            "dist_bert": dist_bert
                        })
                    if len(skipped_windows) > 0:
                        st.info(f"Finestre saltate per l'utente {author}: {skipped_windows}")

                drift_df = pd.DataFrame(drift_data)
                st.write("Tabella metrica drift globale (solo coppie adiacenti temporali, per utente):")
                st.dataframe(drift_df)

                if not drift_df.empty:
                    st.markdown("### Filtra per soglia di drift")
                    js_threshold = st.slider("Soglia JS Divergence (Toxicity)", 0.0, 1.0, 0.3, 0.01, key="slider_js_stylo")
                    eucl_man_threshold = st.slider("Soglia Distanza Euclidea (manual)", 0.0, float(drift_df['dist_manual'].max() or 1), 20.0, 0.1, key="slider_man_stylo")
                    eucl_bert_threshold = st.slider("Soglia Distanza Euclidea (BERT)", 0.0, float(drift_df['dist_bert'].max() or 1), 20.0, 0.1, key="slider_bert_stylo")

                    sopra_js = drift_df[drift_df['js_toxicity'] > js_threshold]
                    sopra_man = drift_df[drift_df['dist_manual'] > eucl_man_threshold]
                    sopra_bert = drift_df[drift_df['dist_bert'] > eucl_bert_threshold]

                    st.write(f"**Coppie finestre con JS > soglia:** {len(sopra_js)}")
                    st.write(f"**Coppie finestre con distanza manual > soglia:** {len(sopra_man)}")
                    st.write(f"**Coppie finestre con distanza BERT > soglia:** {len(sopra_bert)}")

                    st.markdown("#### Finestre sopra soglia (almeno una metrica):")
                    sopra_almeno_una = drift_df[
                        (drift_df['js_toxicity'] > js_threshold) |
                        (drift_df['dist_manual'] > eucl_man_threshold) |
                        (drift_df['dist_bert'] > eucl_bert_threshold)
                    ]
                    st.dataframe(sopra_almeno_una)
        else:
            st.warning("Immetti i dati di connessione nella sidebar e verifica che il database sia attivo.")

    elif drift_type == "Tematico":
        st.header("Analisi drift tematico globale")
        if driver is not None:
            df = get_user_windows(driver, exclude_da_escludere=True)
            if not df.empty:
                drift_data = []
                stance_topic_data = []
                for author in df["author"].unique():
                    user_windows = df[df["author"] == author]["user_window"].tolist()
                    windows_con_date = []
                    skipped_windows = []
                    for win in user_windows:
                        start, end = parse_dates_from_user_window(win)
                        if start is not None and start != '':
                            windows_con_date.append((win, start))
                        else:
                            skipped_windows.append(win)
                    if len(windows_con_date) < 2:
                        continue
                    windows_con_date.sort(key=lambda x: x[1])
                    for i in range(len(windows_con_date)-1):
                        win1 = windows_con_date[i][0]
                        win2 = windows_con_date[i+1][0]
                        sentiment_dist1 = get_post_label_distribution(driver, win1, "sentiment_roberta", SENTIMENT_LABELS)
                        sentiment_dist2 = get_post_label_distribution(driver, win2, "sentiment_roberta", SENTIMENT_LABELS)
                        emotion_dist1 = get_post_label_distribution(driver, win1, "emotion", EMOTION_LABELS)
                        emotion_dist2 = get_post_label_distribution(driver, win2, "emotion", EMOTION_LABELS)
                        topic_dist1 = get_post_topic_distribution(driver, win1, TOPIC_LABELS)
                        topic_dist2 = get_post_topic_distribution(driver, win2, TOPIC_LABELS)
                        dist_sent = jensenshannon(sentiment_dist1, sentiment_dist2)
                        dist_emo = jensenshannon(emotion_dist1, emotion_dist2)
                        dist_topic = jensenshannon(topic_dist1, topic_dist2)
                        drift_data.append({
                            "author": author,
                            "window1": win1,
                            "window2": win2,
                            "js_sentiment": dist_sent,
                            "js_emotion": dist_emo,
                            "js_topic": dist_topic
                        })
                        stance_js = get_stance_drift_on_shared_topics(driver, win1, win2, TOPIC_LABELS)
                        for topic, js in stance_js:
                            stance_topic_data.append({
                                "author": author,
                                "window1": win1,
                                "window2": win2,
                                "topic": topic,
                                "js_stance": js
                            })
                    if len(skipped_windows) > 0:
                        st.info(f"Finestre saltate per l'utente {author}: {skipped_windows}")

                drift_df = pd.DataFrame(drift_data)
                st.write("Tabella drift tematico globale:")
                st.dataframe(drift_df)
                if stance_topic_data:
                    st.subheader("Drift stance su topic condivisi tra finestre")
                    st.dataframe(pd.DataFrame(stance_topic_data))

                if not drift_df.empty:
                    st.markdown("### Filtra per soglia di drift tematico")
                    js_sent_threshold = st.slider("Soglia JS Drift Sentiment", 0.0, 1.0, 0.3, 0.01, key="slider_js_sent")
                    js_emo_threshold = st.slider("Soglia JS Drift Emotion", 0.0, 1.0, 0.3, 0.01, key="slider_js_emo")
                    js_topic_threshold = st.slider("Soglia JS Drift Topic", 0.0, 1.0, 0.3, 0.01, key="slider_js_topic")

                    sopra_sent = drift_df[drift_df['js_sentiment'] > js_sent_threshold]
                    sopra_emo = drift_df[drift_df['js_emotion'] > js_emo_threshold]
                    sopra_topic = drift_df[drift_df['js_topic'] > js_topic_threshold]

                    st.write(f"**Coppie finestre con JS Sentiment > soglia:** {len(sopra_sent)}")
                    st.write(f"**Coppie finestre con JS Emotion > soglia:** {len(sopra_emo)}")
                    st.write(f"**Coppie finestre con JS Topic > soglia:** {len(sopra_topic)}")

                    st.markdown("#### Finestre sopra soglia (almeno una metrica):")
                    sopra_almeno_una = drift_df[
                        (drift_df['js_sentiment'] > js_sent_threshold) |
                        (drift_df['js_emotion'] > js_emo_threshold) |
                        (drift_df['js_topic'] > js_topic_threshold)
                    ]
                    st.dataframe(sopra_almeno_una)
        else:
            st.warning("Immetti i dati di connessione nella sidebar e verifica che il database sia attivo.")



elif section == "Analisi stile embedding":
    st.header("Analisi stile (manual embedding)")

    if driver is not None:
        df = get_user_windows(driver, exclude_da_escludere=True)
        if df.empty:
            st.warning("Nessun nodo User trovato nel database.")
            st.stop()
        st.subheader("Tabella utenti e finestre (puoi copiare l'ID utente/author)")
        st.dataframe(df)
        author_copied = st.text_input("Copia/incolla l'ID utente (author) dalla tabella sopra")
        if author_copied.strip() != "":
            windows = df[df["author"] == author_copied.strip()]["user_window"].tolist()
            if len(windows) == 0:
                st.warning("Nessuna finestra trovata per questo utente. Controlla che l'ID sia corretto.")
            else:
                selected_window = st.selectbox("Seleziona una finestra", windows)
                user_row = df[(df["author"] == author_copied.strip()) & (df["user_window"] == selected_window)]

                # --- CHECK che l'embedding manuale sia presente ---
                if user_row.empty or "manual_embedding_str" not in user_row.columns or pd.isna(user_row["manual_embedding_str"].values[0]):
                    st.warning("Nessun embedding manuale trovato per questa finestra utente.")
                    st.stop()

                embedding_str = user_row["manual_embedding_str"].values[0]
                embedding_cols = [
                    'len_frase', 'caps_ratio', 'ttr', 'slang_count',
                    'smiley_count', 'stopword_ratio', 'exclamation_count',
                    'question_count', 'punctuation_density'
                ]
                embedding_values = [float(x) for x in embedding_str.split(",")]

                st.markdown("**Manual embedding:**")
                embed_df = pd.DataFrame({
                    "feature": embedding_cols,
                    "valore": embedding_values
                })
                st.dataframe(embed_df)

                # --- GENERATE automatic writing style description (ENGLISH) ---
                descr_parts = []
                if embedding_values[0] > 25:
                    descr_parts.append("Writes rather long sentences.")
                else:
                    descr_parts.append("Writes short sentences.")
                if embedding_values[1] > 0.1:
                    descr_parts.append("Uses many capital letters.")
                if embedding_values[2] > 0.7:
                    descr_parts.append("Has a very diverse vocabulary.")
                else:
                    descr_parts.append("Has a rather repetitive vocabulary.")
                if embedding_values[3] > 0:
                    descr_parts.append(f"Frequently uses slang ({embedding_values[3]} per post).")
                if embedding_values[4] > 0:
                    descr_parts.append(f"Often inserts smileys ({embedding_values[4]} per post).")
                if embedding_values[5] > 0.4:
                    descr_parts.append("Avoids many stopwords, has a dry style.")
                else:
                    descr_parts.append("Text rich in stopwords.")
                if embedding_values[6] > 0:
                    descr_parts.append(f"Often uses exclamation marks ({embedding_values[6]} per post).")
                if embedding_values[7] > 0:
                    descr_parts.append(f"Often uses question marks ({embedding_values[7]} per post).")
                if embedding_values[8] > 0.15:
                    descr_parts.append("Style rich in punctuation.")

                description = " ".join(descr_parts)
                st.markdown("**Automatic writing style description:**")
                st.info(description)



                # --- SALVA descrizione su DB come property del nodo User (per quella finestra) ---
                if st.button("Salva descrizione stile su DB"):
                    with driver.session() as session:
                        session.run("""
                            MATCH (u:User {author: $author, user_window: $window})
                            SET u.style_descr = $desc
                        """, {
                            "author": author_copied.strip(),
                            "window": selected_window,
                            "desc": description
                        })
                    st.success("Descrizione stile salvata su Neo4j!")

                # --- CANCELLA descrizione dal DB ---
                if st.button("Cancella descrizione stile da DB"):
                    with driver.session() as session:
                        session.run("""
                            MATCH (u:User {author: $author, user_window: $window})
                            REMOVE u.style_descr
                        """, {
                            "author": author_copied.strip(),
                            "window": selected_window
                        })
                    st.success("Descrizione stile rimossa dal database.")
    else:
        st.warning("Immetti i dati di connessione nella sidebar e verifica che il database sia attivo.")

elif section == "Simula utente":
    st.header("Simula utente (GraphRAG)")

    # ---- SELEZIONE MODELLO LLM ----
    st.subheader("Configurazione modello LLM (Groq)")
    available_models = [
        "llama-3.1-8b-instant",
        "llama-3-3-70b-versatile",
        "llama3-70b-8192",
        "llama3-8b-8192"
    ]
    selected_model = st.selectbox("Scegli il modello LLM:", available_models, index=0, key="groq_model")
    temperature = st.slider("Temperature (controlla creatività):", 0.0, 1.5, 0.7, 0.05, key="groq_temp")

    GROQ_API_KEY = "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"
    client = Groq(api_key=GROQ_API_KEY)

    # ----------- Tabella finestre/post (riassuntiva) -----------
    st.subheader("Tabella post delle finestre utente")
    if driver is not None:
        df = get_window_summary(driver)
        if df.empty:
            st.warning("Nessun post trovato nel database.")
            st.stop()
        st.markdown("**Tabella utenti e finestre temporali** (puoi copiare l'ID utente/author)")
        st.dataframe(df[["author", "user_window", "inizio", "fine", "num_posts"]].drop_duplicates(), use_container_width=True)

        author_copied = st.text_input("Copia/incolla l'ID utente (author) dalla tabella sopra")
        if author_copied.strip() != "":
            author_selected = author_copied.strip()
            windows_available = df[df['author'] == author_selected]['user_window'].unique().tolist()
            if len(windows_available) == 0:
                st.warning("Nessuna finestra trovata per questo author. Controlla di aver copiato l'ID giusto.")
                window_selected = ""
            else:
                window_selected = st.selectbox(
                    "Scegli una finestra (user_window)",
                    windows_available,
                    key="window_select"
                )
        else:
            st.info("Copia e incolla un author per continuare.")
            author_selected = ""
            window_selected = ""
    else:
        st.info("Connettiti a Neo4j per visualizzare la tabella.")
        author_selected = ""
        window_selected = ""

    # ----------- Chat Simulazione e Matching POST-PER-POST -----------
    if author_selected and window_selected:
        st.markdown("---")
        st.subheader("Seleziona il post da simulare (opzionale, puoi lasciare vuoto per domande generiche)")

        # Filtro i post della finestra selezionata
        posts_df = df[(df["author"] == author_selected) & (df["user_window"] == window_selected)]
        if posts_df.empty:
            st.warning("Nessun post trovato per questa finestra.")
            st.stop()

        # Tabella post
        columns_for_quickview = ["id", "topic", "entity", "stance", "sentiment", "emotion", "toxicity", "publish_date"]
        st.markdown("**Tabella dei post nella finestra selezionata:**")
        st.dataframe(posts_df[columns_for_quickview], use_container_width=True)

        # Input per post_id (opzionale)
        post_id_selected = st.text_input(
            "Copia/incolla il post_id dalla tabella sopra per simulare il post (lascia vuoto per domanda generica)",
            value="",
            key="post_id_input"
        )

        # Seleziona il post specifico (se fornito)
        selected_post = None
        if post_id_selected.strip() != "":
            post_row = posts_df[posts_df["id"] == post_id_selected].to_dict(orient="records")
            if len(post_row) > 0:
                selected_post = post_row[0]
            else:
                st.warning("post_id non valido: nessun post trovato.")

        # Prendi la descrizione stilometrica della finestra
        # Supponiamo che in get_window_summary ci sia style_descr tra le colonne
        window_style_descr = posts_df["style_descr"].iloc[0] if "style_descr" in posts_df.columns and posts_df["style_descr"].notna().any() else None
        # Calcola il sentiment/emotion/stance dominante della finestra (per prompt generico)
        dominant_sentiment = posts_df["sentiment"].mode()[0] if posts_df["sentiment"].notna().any() else None
        dominant_emotion = posts_df["emotion"].mode()[0] if posts_df["emotion"].notna().any() else None
        dominant_toxicity = posts_df["toxicity"].mean() if posts_df["toxicity"].notna().any() else None
        dominant_entity = posts_df["entity"].mode()[0] if posts_df["entity"].notna().any() else None
        dominant_topic = posts_df["topic"].mode()[0] if posts_df["topic"].notna().any() else None

        # ---- PROMPT BUILDER ----
        def build_system_prompt(
        style_descr, selected_post=None,
        dominant_sentiment=None, dominant_emotion=None,
        dominant_toxicity=None, dominant_entity=None, dominant_topic=None
        ):
            style_section = f"\n[STYLE DESCRIPTION]\n{style_descr.strip()}\n" if style_descr else ""
            if selected_post:
             return (
                f"You are simulating the personality, opinions, and interests of a social media user."
                f"{style_section}"
                f"\nALWAYS reply in first person, as if you are that user, using 'I' and 'my'. "
                f"Do NOT analyze or comment as an assistant, just write as if you are the user.\n"
                f"Topic: {selected_post.get('topic','')} | Entity: {selected_post.get('entity','')} | "
                f"Stance: {selected_post.get('stance','')} | Sentiment: {selected_post.get('sentiment','')} | "
                f"Emotion: {selected_post.get('emotion','')} | Toxicity: {selected_post.get('toxicity','')} | "
                f"Post ID: {selected_post.get('id','')}"
            )
            else:
                toxicity_str = f"{dominant_toxicity:.2f}" if dominant_toxicity is not None else "N/A"
            return (
                f"You are simulating the personality, opinions, and interests of a social media user."
                f"{style_section}"
                f"\nALWAYS reply in first person, as if you are that user, using 'I' and 'my'. "
                f"Do NOT analyze or comment as an assistant, just write as if you are the user.\n"
                f"Dominant topic: {dominant_topic} | Dominant entity: {dominant_entity} | "
                f"Dominant stance: N/A | Dominant sentiment: {dominant_sentiment} | "
                f"Dominant emotion: {dominant_emotion} | Mean toxicity: {toxicity_str}"
            )

        user_question = st.text_input("Fai una domanda su questo post o generica sull'autore...", key="chatbox_main")

        if 'chat_history' not in st.session_state:
            st.session_state['chat_history'] = []

        # ------- Estrattore attributi per accuracy -------
        def extract_attribute_from_text(text, attribute):
            text = text.lower()
            if attribute == "stance":
                m = re.search(r'\bstance\s*[:\-]?\s*([a-zA-Z]+)', text)
                if m:
                    return m.group(1).strip().lower()
                for val in ["favour", "against", "neutral"]:
                    if val in text:
                        return val
            if attribute == "emotion":
                for emo in ["anger", "joy", "sadness"]:
                    if emo in text:
                        return emo
            if attribute == "sentiment":
                for val in ["positive", "negative", "neutral"]:
                    if val in text:
                        return val
            if attribute == "entity":
                m = re.search(r'entity\s*[:\-]?\s*([a-zA-Z0-9_ ]+)', text)
                if m:
                    return m.group(1).strip().lower()
                m2 = re.search(r'about ([a-zA-Z0-9_ ]+)', text)
                if m2:
                    return m2.group(1).strip().lower()
                # Cerca tra tutte le entity
                for ent in posts_df["entity"].dropna().unique():
                    if ent.lower() in text:
                        return ent.lower()
            return None

        # ------- Accuracy su attributi -------
        def calculate_accuracy_single(history, selected_post, attribute):
            match = 0
            tot = 0
            for turn in history:
                pred = extract_attribute_from_text(turn["answer"], attribute)
                gt = selected_post.get(attribute, None)
                if pred is not None and gt:
                    tot += 1
                    if pred.lower() == str(gt).lower():
                        match += 1
            return match / tot if tot > 0 else None

        # ------- Precision/Recall info grafo -------
        def calculate_precision_recall(history, entity_list, topic_list):
            tp = 0
            tot = 0
            for turn in history:
                answer = turn["answer"].lower()
                matched_entity = any(e.lower() in answer for e in entity_list if e)
                matched_topic = any(t.lower() in answer for t in topic_list if t)
                if matched_entity or matched_topic:
                    tp += 1
                tot += 1
            precision = tp / tot if tot > 0 else None
            # recall: percent of unique info present in chat
            unique_mentioned = set()
            for turn in history:
                answer = turn["answer"].lower()
                for e in entity_list:
                    if e and e.lower() in answer:
                        unique_mentioned.add(e.lower())
                for t in topic_list:
                    if t and t.lower() in answer:
                        unique_mentioned.add(t.lower())
            possible = len(set([e.lower() for e in entity_list if e] + [t.lower() for t in topic_list if t]))
            recall = len(unique_mentioned) / possible if possible > 0 else None
            return precision, recall

        def ask_groq_chat(history, user_input, context_str="", model_name="llama3-70b-8192", temp=0.7):
            messages = []
            if context_str:
                messages.append({"role": "system", "content": context_str})
            for turn in history[-2:]:
                messages.append({"role": "user", "content": turn["question"]})
                messages.append({"role": "assistant", "content": turn["answer"]})
            messages.append({"role": "user", "content": user_input})

            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temp,
                max_tokens=400,
                top_p=0.95,
                stream=False,
                stop=None,
            )
            return completion.choices[0].message.content

        if st.button("Invia domanda") and user_question:
            system_prompt = build_system_prompt(
                window_style_descr, selected_post,
                dominant_sentiment, dominant_emotion, dominant_toxicity,
                dominant_entity, dominant_topic
            )
            with st.spinner(f"Sto generando una risposta... ({selected_model})"):
                risposta = ask_groq_chat(
                    st.session_state['chat_history'],
                    user_question,
                    system_prompt,
                    model_name=selected_model,
                    temp=temperature
                )
            st.session_state['chat_history'].append({"question": user_question, "answer": risposta})

        for turn in st.session_state['chat_history']:
            st.markdown(f"**You:** {turn['question']}")
            st.markdown(f"**User simulation:** {turn['answer']}")

        st.markdown("---")
        # Accuracy su attributi se c'è un post selezionato
        if selected_post:
            st.markdown("### Accuracy su attributi di questo post:")
            for attr in ["stance", "emotion", "sentiment", "entity"]:
                acc = calculate_accuracy_single(st.session_state['chat_history'], selected_post, attr)
                if acc is not None:
                    st.write(f"**Accuracy {attr}:** {acc:.2f}")
                else:
                    st.write(f"**Accuracy {attr}:** Non valutabile per questa domanda/post.")
            st.markdown("---")

        # Precision/recall su tutte le domande fatte (anche generiche)
        entity_list = posts_df["entity"].dropna().unique().tolist()
        topic_list = posts_df["topic"].dropna().unique().tolist()
        precision, recall = calculate_precision_recall(st.session_state['chat_history'], entity_list, topic_list)
        st.markdown(f"**Precision (info richiamate dal grafo):** `{precision if precision is not None else 'N/A'}`")
        st.markdown(f"**Recall (copertura info grafo):** `{recall if recall is not None else 'N/A'}`")

        st.markdown("---")
    else:
        st.info("Copia e incolla il post_id dalla tabella per continuare oppure poni una domanda generica per simulare l'utente.")

