import random
import string
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.lm import MLE, Laplace
from nltk.lm.preprocessing import padded_everygram_pipeline, pad_both_ends
from nltk.util import ngrams as nltk_ngrams

nltk.download("popular", quiet=True)

# ── First damage plots ────────────────────────────────────────────────────────────────

def plot_log_damage_distribution(df):
    plt.figure(figsize=(10, 5))
    plt.hist(np.log1p(df["damage"]), bins=50, edgecolor="black")
    plt.title("Distribution of Financial Damage (Log Scale)", fontsize=14)
    plt.xlabel("log(1 + Financial Damage)", fontsize=12)
    plt.ylabel("Number of Events", fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_zero_vs_nonzero_damage(df):
    zero_damage    = (df["damage"] == 0).sum()
    non_zero_damage = (df["damage"] > 0).sum()
    zero_total     = df.loc[df["damage"] == 0, "damage"].sum()
    non_zero_total = df.loc[df["damage"] > 0, "damage"].sum()
    labels = [
        f"Zero damage\n{zero_damage:,} events\n${zero_total:,.0f}",
        f"Non-zero damage\n{non_zero_damage:,} events\n${non_zero_total:,.0f}",
    ]
    plt.figure(figsize=(7, 7))
    plt.pie(
        [zero_damage, non_zero_damage],
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 11},
    )
    plt.title("Zero vs Non-Zero Financial Damage Events", fontsize=14, pad=15)
    plt.tight_layout()
    plt.show()

def plot_log_damage_above_zero(df):
    non_zero = df[df["damage"] > 0]
    plt.figure(figsize=(10, 5))
    plt.hist(np.log1p(non_zero["damage"]), bins=50, edgecolor="black")
    plt.title("Distribution of Non-Zero Financial Damage (Log Scale)", fontsize=14)
    plt.xlabel("log(1 + Financial Damage)", fontsize=12)
    plt.ylabel("Number of Events", fontsize=12)
    plt.tight_layout()
    plt.show()

# ── Constants ────────────────────────────────────────────────────────────────

TIER_LABELS = {0: "zero", 1: "very low", 2: "low", 3: "medium", 4: "high", 5: "extreme"}

DAMAGE_KEYWORDS = [
    "agressive", "destroy", "casualty", "injure", "collapse", "cost",
    "debris", "loss", "destruction", "fatal", "death", "worst",
    "structural", "flood", "crush", "devastate", "ruin", "terrible",
]

_PADDING = {"<s>", "</s>"}


def assign_damage_tiers(df):
    df["damage_tier"] = 0
    nonzero_mask = df["damage"] > 0
    bins = [0, 1_000, 10_000, 100_000, 1_000_000, float("inf")]
    df.loc[nonzero_mask, "damage_tier"] = pd.cut(
        df.loc[nonzero_mask, "damage"],
        bins=bins,
        labels=[1, 2, 3, 4, 5],
        right=False,
        include_lowest=True
    ).astype(int)
    df["damage_tier_label"] = df["damage_tier"].map(TIER_LABELS)

# ── Tokeniser ────────────────────────────────────────────────────────────────

wnl = nltk.stem.WordNetLemmatizer()
_punct_table = str.maketrans("", "", string.punctuation)
stopwords = nltk.corpus.stopwords.words("english")

def custom_tokenizer_lemmatizer(text: str) -> list:
    text = text.lower().translate(_punct_table)
    text_tokens = nltk.word_tokenize(text)
    output = []
    for w, pos in nltk.pos_tag(text_tokens, tagset="universal"):
        if pos in ["VERB"]:
            pos = "v"
        elif pos in ["ADJ"]:
            pos = "a"
        elif pos in ["ADV"]:
            pos = "r"
        elif pos in ["NOUN"]:
            pos = "n"
        else:
            pos = "n"

        l = wnl.lemmatize(w, pos=pos)

        if l not in stopwords:
            output.append(l)

    return output

# ── N-gram / bigram models ────────────────────────────────────────────────────

def fit_mle_and_top_ngrams(token_lists, order=2, top_k=15, max_samples=20_000, seed=42):
    if len(token_lists) > max_samples:
        token_lists = random.Random(seed).sample(token_lists, max_samples)

    train_data, vocab = padded_everygram_pipeline(order, token_lists)
    model = MLE(order)
    model.fit(train_data, vocab)

    counter = Counter()
    cfd = model.counts._counts[order]

    for context in cfd.conditions():
        if any(t in _PADDING for t in context):
            continue
        for word, count in cfd[context].items():
            if word not in _PADDING:
                counter[context + (word,)] = count

    return model, counter.most_common(top_k)


def top_ngrams_by_damage_tier(df, token_col, order=2, top_k=15, max_samples=20_000):
    models, results = {}, {}

    for tier in sorted(df["damage_tier"].unique()):
        token_lists = df.loc[df["damage_tier"] == tier, token_col].tolist()
        models[tier], results[tier] = fit_mle_and_top_ngrams(token_lists, order, top_k, max_samples)

    return models, results

# ── Perplexity ────────────────────────────────────────────────────────────────

def fit_laplace(token_lists, order=2, max_samples=20_000, seed=42):
    if len(token_lists) > max_samples:
        token_lists = random.Random(seed).sample(token_lists, max_samples)
    train_data, vocab = padded_everygram_pipeline(order=order, text=token_lists)
    model = Laplace(order=order)
    model.fit(train_data, vocab)
    return model


def compute_perplexity(model, token_lists, order, max_samples=5_000, seed=42):
    if len(token_lists) > max_samples:
        token_lists = random.Random(seed).sample(token_lists, max_samples)
    test_ngrams = []
    for tokens in token_lists:
        test_ngrams += list(nltk_ngrams(pad_both_ends(tokens, n=order), n=order))
    return model.perplexity(test_ngrams)


def cross_perplexity_matrix(df, token_col, order=2):
    tiers = sorted(df["damage_tier"].unique())
    # Fit one Laplace model per tier
    models = {
        tier: fit_laplace(df[df["damage_tier"] == tier][token_col].tolist(), order=order)
        for tier in tiers
    }
    # Evaluate every model on every tier's test corpus
    matrix = np.zeros((len(tiers), len(tiers)))
    for i, train_tier in enumerate(tiers):
        for j, test_tier in enumerate(tiers):
            test_lists = df[df["damage_tier"] == test_tier][token_col].tolist()
            matrix[i, j] = compute_perplexity(models[train_tier], test_lists, order)
    return matrix

# ── TF-IDF model ─────────────────────────────────────────────────────────────

def load_or_train_tfidf_model(df):
    import joblib
    from pathlib import Path
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split, GridSearchCV, KFold

    model_file = Path("tfidf_logistic_cv.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["damage_tier"],
        test_size=0.2, random_state=42, stratify=df["damage_tier"]
    )

    if model_file.exists():
        print("Loading saved model...")
        tfidf_logistic_cv = joblib.load(model_file)

    else:
        print("Training model...")

        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(lowercase=False, min_df=1e-3)),
            ("clf", LogisticRegression(max_iter=10000, solver="liblinear"))
        ])

        tfidf_logistic_cv = GridSearchCV(
            pipe,
            {
                "tfidf__ngram_range": [(1,1), (1,2)],
                "clf__C": [5,10,50]
            },
            scoring="accuracy",
            cv=KFold(n_splits=3, shuffle=True, random_state=42),
            n_jobs=1
        )

        tfidf_logistic_cv.fit(X_train, y_train)
        joblib.dump(tfidf_logistic_cv, model_file)

    return tfidf_logistic_cv, X_train, X_test, y_train, y_test


# ── Word2Vec / embeddings ─────────────────────────────────────────────────────

def load_or_train_phraser(df):
    import joblib
    from pathlib import Path
    from gensim.models.phrases import Phrases, FrozenPhrases, ENGLISH_CONNECTOR_WORDS

    phraser_file = Path("phraser.pkl")
    corpus_file  = Path("corpus_phrased.pkl")

    if phraser_file.exists() and corpus_file.exists():

        print("Loading saved phrase model...")

        phraser        = joblib.load(phraser_file)
        corpus_phrased = joblib.load(corpus_file)

    else:

        print("Training phrase model...")

        corpus_tok = df["full_tokens"].tolist()

        phraser = FrozenPhrases(
            Phrases(
                corpus_tok,
                min_count=30,
                connector_words=ENGLISH_CONNECTOR_WORDS
            )
        )

        corpus_phrased = [phraser[doc] for doc in corpus_tok]

        joblib.dump(phraser, phraser_file)
        joblib.dump(corpus_phrased, corpus_file)

    print("Phrase model ready.")
    return phraser, corpus_phrased


def plot_total_vs_high_damage(df):
    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax2 = ax1.twinx()

    df.groupby("year").size().plot(ax=ax1, color="grey", alpha=0.5, label="Total events")
    df.groupby("year")["damage_tier"].apply(lambda x: (x >= 3).sum()).plot(ax=ax2, color="red", label="High-damage events")

    ax1.set_ylabel("Total events")
    ax2.set_ylabel("High-damage events")
    plt.title("Total vs high-damage events over time")

    fig.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))

    plt.tight_layout()
    plt.show()


def plot_cluster_distribution_post2008(df):
    df_post2008 = df[df["year"] >= 2008]

    ax = df_post2008.groupby("year")["emb_cluster"].value_counts(normalize=True).unstack().plot(
        figsize=(14, 5),
        title="Narrative cluster distribution over time (2008–)"
    )

    ax.legend(
        title="emb_cluster",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    plt.tight_layout()
    plt.show()


def plot_cluster_distribution(df):
    from sklearn.cluster import KMeans

    X_emb = np.stack(df["doc_embedding"].values)

    km = KMeans(
        n_clusters=6,
        random_state=42,
        n_init=10
    )

    df["emb_cluster"] = km.fit_predict(X_emb)

    df["begin_date_time"] = pd.to_datetime(
        df["begin_date_time"],
        format="%d-%b-%y %H:%M:%S",
        errors="coerce"
    )

    df["year"] = df["begin_date_time"].dt.year

    df.groupby("year")["emb_cluster"].value_counts(normalize=True).unstack().plot(
        figsize=(14, 5),
        title="Narrative cluster distribution over time",
        legend=False
    )

    plt.legend(
        title="emb_cluster",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    plt.show()


def document2vec(tokens, wv, phraser=None):
    if phraser:
        tokens = phraser[tokens]
    try:
        return wv.get_mean_vector(keys=tokens, ignore_missing=True)
    except ValueError:
        return np.zeros(wv.vector_size)


def build_embedding_matrix(vocab, w2v, embedding_dim=150):
    matrix = np.random.uniform(-0.05, 0.05, (len(vocab), embedding_dim))
    oov = []
    for i, w in enumerate(vocab):
        try:
            matrix[i] = w2v.get_vector(w, norm=True)
        except KeyError:
            matrix[i] = matrix[1]
            oov.append(w)
    return matrix, oov

# ── BLSTM builder & trainer ───────────────────────────────────────────────────

def build_blstm(vectorize_layer, embedding_matrix, embedding_dim, n_classes, name="BLSTM"):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    model = tf.keras.Sequential([
        layers.Input(shape=(1,), dtype="string"),
        vectorize_layer,
        layers.Embedding(
            input_dim=embedding_matrix.shape[0],
            output_dim=embedding_dim,
            embeddings_initializer=keras.initializers.Constant(embedding_matrix),
            mask_zero=True,
            trainable=False,
            name="embedding",
        ),
        layers.Bidirectional(layers.LSTM(64)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(n_classes, activation="softmax"),
    ], name=name)
    return model


def compile_and_train_blstm(model, X_train, y_train, X_test, y_test, weights_path, epochs=60):
    from tensorflow import keras
    from tensorflow.keras import losses, optimizers

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4),
        loss=losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=['accuracy']
    )

    early_stopping_cb = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, verbose=1)

    history_frozen = model.fit(
        X_train.to_numpy(), y_train.to_numpy(),
        validation_data=(X_test.to_numpy(), y_test.to_numpy()),
        batch_size=128, epochs=epochs,
        callbacks=[early_stopping_cb]
    )

    model.save_weights(weights_path)
    return history_frozen


# ── Plot helpers ──────────────────────────────────────────────────────────────

def make_pivot(data, bin_col):
    p = data.groupby(["damage_bin", bin_col], observed=True).size().unstack(fill_value=0)
    return p.div(p.sum(axis=1), axis=0)


def plot_narrative_length_heatmap(df):
    df["episode_length"] = df["episode_narrative"].apply(len)
    df["event_length"]   = df["event_narrative"].apply(len)

    all_lengths = pd.concat([df["episode_length"], df["event_length"]])
    log_bins    = np.logspace(np.log10(all_lengths.clip(lower=1).min()),
                              np.log10(all_lengths.max()), 13)
    bin_labels  = [f"{int(log_bins[i])}-{int(log_bins[i+1])}" for i in range(len(log_bins) - 1)]

    df_top = df.copy()
    log_edges = np.concatenate([[-1, 0], np.logspace(0, np.log10(1 + df["damage"].max()), 7)])
    damage_labels = ["zero", "1–10", "10–100", "100–1k", "1k–10k", "10k–100k", "100k–1M", "1M+"]

    df_top["damage_bin"] = pd.cut(df_top["damage"], bins=log_edges, labels=damage_labels, include_lowest=True)
    df_top["ep_bin"] = pd.cut(df_top["episode_length"], bins=log_bins,  labels=bin_labels, include_lowest=True)
    df_top["ev_bin"] = pd.cut(df_top["event_length"], bins=log_bins,  labels=bin_labels, include_lowest=True)

    pivot_ep = make_pivot(df_top, "ep_bin")
    pivot_ev = make_pivot(df_top, "ev_bin")

    order = pivot_ep.idxmax(axis=1).sort_values().index
    pivot_ep, pivot_ev = pivot_ep.loc[order], pivot_ev.loc[order]
    vmax = max(pivot_ep.values.max(), pivot_ev.values.max())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 8))
    for ax, pivot, title in [
        (ax1, pivot_ep, "Episode Narrative"),
        (ax2, pivot_ev, "Event Narrative"),
    ]:
        sns.heatmap(pivot, cmap="YlOrRd", ax=ax, linewidths=0.3,
                    vmin=0, vmax=vmax, cbar_kws={"label": "Proportion of events"})
        ax.set_title(f"{title} Length by damage tier")
        ax.set_xlabel("Text length (characters)")
        ax.tick_params(axis="x", rotation=45)

    ax2.set_ylabel("")
    plt.suptitle("Narrative Length Distributions by damage tier (row-normalised)")
    plt.tight_layout()
    plt.show()


def plot_bigrams_grid(ngrams_by_tier, title):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, (tier, label) in enumerate(TIER_LABELS.items()):
        words  = [" ".join(bg) for bg, _ in ngrams_by_tier[tier]]
        counts = [cnt for _, cnt in ngrams_by_tier[tier]]
        axes[i].barh(words[::-1], counts[::-1])
        axes[i].set_title(f"Tier {tier}: {label}")
        axes[i].set_xlabel("Frequency")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_perplexity_heatmaps(ep_perp, ev_perp, tier_names):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    for ax, matrix, title in [
        (ax1, ep_perp, "Episode Narrative"),
        (ax2, ev_perp, "Event Narrative"),
    ]:
        sns.heatmap(
            pd.DataFrame(matrix, index=tier_names, columns=tier_names),
            annot=True, fmt=".0f", cmap="YlOrRd", ax=ax
        )
        ax.set_xlabel("Test tier")
        ax.set_ylabel("Model trained on")
        ax.set_title(f"Cross-Perplexity — {title} (Bigram, Laplace)")

    plt.tight_layout()
    plt.show()


def plot_tfidf_terms(df):
    from sklearn.feature_extraction.text import TfidfVectorizer
    tfidf = TfidfVectorizer(lowercase=False, min_df=1e-3)
    X = tfidf.fit_transform(df["clean_text"])
    feature_names = tfidf.get_feature_names_out()
    top_terms = pd.DataFrame(
        {tier: np.asarray(X[df["damage_tier_label"].values == tier].mean(axis=0)).flatten()
         for tier in df["damage_tier_label"].unique()},
        index=feature_names
    ).T
    # Plot top 15 terms per tier
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, tier in enumerate(top_terms.index):
        top = top_terms.loc[tier].nlargest(15)
        axes[i].barh(top.index[::-1], top.values[::-1])
        axes[i].set_title(tier)
        axes[i].set_xlabel("Mean TF-IDF score")
    plt.suptitle("Top 15 TF-IDF Terms per Damage Tier")
    plt.tight_layout()
    plt.show()


def prepare_damage_only_data(df):
    from sklearn.model_selection import train_test_split

    df_damage = df[df["damage_tier"] > 0].reset_index(drop=True)
    df_damage["damage_tier_remapped"] = df_damage["damage_tier"] - 1  # Output neurons expect 0-4 and we had 1-5 after cutting out the first neuron/tier

    X_train_damage, X_test_damage, y_train_damage, y_test_damage = train_test_split(
        df_damage["clean_text"], df_damage["damage_tier_remapped"],
        test_size=0.2, random_state=42, stratify=df_damage["damage_tier_remapped"]
    )

    n_classes_damage = df_damage["damage_tier"].nunique()
    return df_damage, X_train_damage, X_test_damage, y_train_damage, y_test_damage, n_classes_damage


def plot_states_predicted_vs_true_w2v(df, model):
    fig, axes = plt.subplots(5, 2, figsize=(16, 20))
    axes = axes.flatten()
    colors = plt.cm.tab10.colors

    top10_states_damage = (
        df.groupby("state")[["damage",]]
        .sum().sum(axis=1)
        .nlargest(10)
        .index
    )

    for i, state in enumerate(top10_states_damage):
        df_state = df[df["state"] == state].copy()

        preds = np.argmax(model.predict(df_state["clean_text"].to_numpy()), axis=1)
        df_state["neural_pred"] = preds

        df_state.groupby("year").apply(lambda g: (g["neural_pred"] >= 3).mean()).plot(
            ax=axes[i], color=colors[i], label="Predicted"
        )
        df_state.groupby("year").apply(lambda g: (g["damage_tier"] >= 3).mean()).plot(
            ax=axes[i], color=colors[i], linestyle="--", alpha=0.5, label="True"
        )

        axes[i].set_title(state)
        axes[i].set_ylabel("Proportion high-damage")
        axes[i].set_xlabel("Year")
        axes[i].legend()

    plt.suptitle("Predicted vs true proportion of high-damage events — top 10 damaged states", y=1.01)
    plt.tight_layout()
    plt.show()

    return top10_states_damage


def plot_yearly_cosine_similarity(df, top10_states_damage):
    from sklearn.metrics.pairwise import cosine_similarity

    fig, axes = plt.subplots(5, 2, figsize=(16, 20))
    axes = axes.flatten()
    colors = plt.cm.tab10.colors

    for i, state in enumerate(top10_states_damage):
        df_state = df[df["state"] == state]

        # Mean embedding of top 10 most damaging events per year
        year_centroids = (
            df_state.groupby("year")
            .apply(lambda g: np.stack(g.nlargest(10, "damage")["doc_embedding"].values).mean(axis=0))
        )

        # Cosine similarity between consecutive years
        years = year_centroids.index.tolist()
        similarities = [
            cosine_similarity(year_centroids[years[j]].reshape(1, -1),
                              year_centroids[years[j+1]].reshape(1, -1))[0][0]
            for j in range(len(years) - 1)
        ]

        axes[i].plot(years[1:], similarities, color=colors[i])
        axes[i].set_title(state)
        axes[i].set_ylabel("Cosine similarity (year to year)")
        axes[i].set_xlabel("Year")
        axes[i].set_ylim(0, 1)

    plt.suptitle("Year-to-year linguistic similarity of top 10 most damaging events — top 10 damaged states", y=1.01)
    plt.tight_layout()
    plt.show()


def plot_states_predicted_vs_true_damage(df, model, top10_states_damage):
    fig, axes = plt.subplots(5, 2, figsize=(16, 20))
    axes = axes.flatten()
    colors = plt.cm.tab10.colors

    for i, state in enumerate(top10_states_damage):
        df_state = df[df["state"] == state].copy()
        df_state_damage = df_state[df_state["damage_tier"] > 0].copy()

        preds = np.argmax(model.predict(df_state_damage["clean_text"].to_numpy()), axis=1) + 1
        df_state_damage["neural_pred"] = preds

        df_state_damage.groupby("year").apply(lambda g: (g["neural_pred"] >= 4).mean()).plot(
            ax=axes[i], color=colors[i], label="Predicted"
        )
        df_state_damage.groupby("year").apply(lambda g: (g["damage_tier"] >= 4).mean()).plot(
            ax=axes[i], color=colors[i], linestyle="--", alpha=0.5, label="True"
        )

        axes[i].set_title(state)
        axes[i].set_ylabel("Proportion high-damage")
        axes[i].set_xlabel("Year")
        axes[i].legend()

    plt.suptitle("Predicted vs true proportion of high-damage events — top 10 damaged states (damage-only model)", y=1.01)
    plt.tight_layout()
    plt.show()


def plot_top5_damage_model(top5_per_year, model):
    top5_texts = top5_per_year["clean_text"].to_numpy()
    top5_per_year["neural_pred_d"] = np.argmax(model.predict(top5_texts), axis=1) + 1

    fig, ax = plt.subplots(figsize=(14, 5))

    top5_per_year.groupby("year")["neural_pred_d"].mean().plot(
        ax=ax, color="red", label="Mean predicted tier"
    )

    for _, group in top5_per_year.groupby("year"):
        ax.scatter(group["year"], group["damage_tier"], color="blue", alpha=0.5)

    ax.set_title("Predicted vs true damage tier — top 5 most damaging events per year (damage-only model)")
    ax.set_ylabel("Damage tier")
    ax.set_xlabel("Year")
    ax.legend(handles=[
        plt.Line2D([0], [0], color="red", label="Mean predicted tier"),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', alpha=0.5, label="True tier")
    ])
    plt.show()


def plot_top5_predicted_vs_true(df, model):
    fig, ax = plt.subplots(figsize=(14, 5))

    top5_per_year = (
        df.groupby("year")
        .apply(lambda g: g.nlargest(5, "damage"))
        .reset_index(drop=True)
    )

    top5_per_year["neural_pred"] = np.argmax(model.predict(top5_per_year["clean_text"].to_numpy()), axis=1)

    top5_per_year.groupby("year")["neural_pred"].mean().plot(
        ax=ax, color="red", label="Mean predicted tier"
    )

    for _, group in top5_per_year.groupby("year"):
        ax.scatter(group["year"], group["damage_tier"], color="blue", alpha=0.5)

    ax.set_title("Predicted vs true damage tier — top 5 most damaging events per year")
    ax.set_ylabel("Damage tier")
    ax.set_xlabel("Year")
    ax.legend(handles=[
        plt.Line2D([0], [0], color="red", label="Mean predicted tier"),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', alpha=0.5, label="True tier")
    ])
    plt.show()

    return top5_per_year


def plot_top10_states_damage(df):
    top10_states = (
        df.groupby(["state", "year"])
        .apply(lambda g: g.nlargest(5, "damage")["damage"].sum())
        .groupby("state")
        .sum()
        .nlargest(10)
        .index
    )

    colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(5, 2, figsize=(16, 20))
    axes = axes.flatten()

    for i, state in enumerate(top10_states):
        (
            df[df["state"] == state]
            .groupby("year")
            .apply(lambda g: g.nlargest(5, "damage")["damage"].sum())
            .plot(ax=axes[i], title=state, color=colors[i])
        )
        axes[i].set_ylabel("Total damage ($)")
        axes[i].set_xlabel("Year")

    plt.suptitle("Total damage of top 5 events per year — top 10 most affected states", y=1.01)
    plt.tight_layout()
    plt.show()


def plot_training(history_dict):
    acc = history_dict['accuracy']
    val_acc = history_dict['val_accuracy']
    loss = history_dict['loss']
    val_loss = history_dict['val_loss']

    epochs = range(1, len(loss) + 1)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, 'b--', label='Training')
    plt.plot(epochs, val_loss, 'r-', label='Validation')
    plt.xlabel('Epochs')
    plt.ylabel('Cross-Entropy Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, acc, 'b--', label='Training')
    plt.plot(epochs, val_acc, 'r-', label='Validation')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend(loc='lower right')

    plt.show()
