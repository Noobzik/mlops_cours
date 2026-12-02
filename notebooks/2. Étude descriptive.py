import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Lançons-nous dès à présent dans le vif du sujet ! Comme tout bon Data Scientist, il faut bien évidemment au préalable manipuler les données pour mieux les comprendre. En plus d'avoir en tête des informations descriptives sur nos données, nous allons pouvoir étudier quelles sont les caractéristiques qui seront pertinentes lorsque nous aborderons la phase de modélisation.

    <blockquote><p>🙋 <b>Ce que nous allons faire</b></p>
    <ul>
        <li>Récolter un échantillon du jeu de données et l'étudier.</li>
        <li>Comprendre les différentes caractéristiques présentes.</li>
        <li>Identifier les variables pertinentes pour l'objectif.</li>
    </ul>
    </blockquote>

    <img src="https://media.giphy.com/media/lOfpvYQoiJW03vpJhP/giphy.gif" width="300" />
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Récupération des données

    Le jeu de données que nous allons manipuler contient des événements utilisateurs sur une plateforme E-Commerce. Pour cela, nous disposons de près de 7 mois d'enregistrements où, pour chaque événement (produit visité, ajout au panier, achat, ...), nous disposons des informations suivante.

    - `event_time` : le timestamp de l'événement (format UTC).
    - `event_type` : le type d'événement.
    - `product_id` : un identifiant unique associé au produit.
    - `category_id` : un identifiant unique associé à la catégorie du produit.
    - `category_code` : un code associé à la catégorie du produit.
    - `brand` : la marque du produit.
    - `price` : le prix du produit.
    - `user_id` : un identifiant unique associé à l'utilisateur.
    - `user_session` : un identifiant temporaire pour une session utilisateur.

    /// attention | Attention!

    L'intégralité du jeu de données totalise près de 50 Go de fichiers. Pour cela, nous allons dans un premier temps étudier un échantillon.
    ///

    L'objectif pour cette plateforme est **d'optimiser les offres ciblées d'opérations marketing** en proposant des réductions pour les utilisateurs **pendant leur parcours d'achat**. Pour cela, on s'intéresse à savoir si, au cours d'une session, un utilisateur va acheter un produit ou non, en fonction de son parcours connu jusqu'ici.

    Nous devons mieux connaître quelles sont les informations dont nous avons à disposition pour construire, par la suite, des variables qui apporteront le maximum d'information à notre modèle prédictif.

    Commençons par <a href="https://blent-learning-user-ressources.s3.eu-west-3.amazonaws.com/training/ml_engineer_facebook/data/sample.csv" target="_blank">récupérer les données</a>.

    /// admonition | information

    Pour information, les données sont disponibles dans le dossier `data`
    ///
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Chargeons avec la librairie `pandas` l'échantillon téléchargé.
    """)
    return


@app.cell
def _():
    import os
    import numpy as np
    import polars as pl

    # The expanduser function expands '~' into an absolute path
    data = pl.read_csv(os.path.expanduser("data/sample.csv"))

    print("Sample size:", data.shape[0])
    print("Memory usage: {:2.2f} Mb".format(data.estimated_size() / 1e6))

    data.head()
    return data, np, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Cet échantillon des données brutes contient 1,24 million de lignes. Regardons en détails quelles sont les informations présentes dans ces données brutes. Comme évoqué précédemment, nous retrouvons les colonnes mentionnées.

    - Tout d'abord, deux colonnes indiquent la temporalité et le type d'événement : c'est le cas des colonnes `event_time`, indiquant la date et le temps où l'événement a eu lieu au format UTC (norme <a href="https://fr.wikipedia.org/wiki/ISO_8601" taret="_blank">ISO 8601</a>), et `event_type` pour le type d'événement.
    - Ensuite, certains variables concernent l'utilisateur, notamment `user_id` et `user_session`.
    - Enfin, les autres informations sont relatives au produit concerné par l'événement : ce sont les colonnes `product_id`, `category_id`, `category_code`, `brand` et `price`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Statistiques sur les événements

    Étudions chaque variable, indépendamment des autres avec des **analyses univariées**.

    _Si c'est la première fois que vous chargez Matplotlib, un délai de chargement est nécessaire pour construire le font cache._
    """)
    return


@app.cell
def _():
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Permet d'appliquer le style graphique de Seaborn par défaut sur matplotlib
    sns.set_theme()
    return plt, sns


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pour mieux comprendre la chronologie des événements, nous allons extraire des caractéristiques temporelles de la colonne `event_time`. Grâce à son API, Polars offre plusieurs méthodes pour manipuler les heures et les dates.

    Comme nos horodatages sont encodés sous la forme `2019-10-01 05:17:49 UTC`, Polars n'est pas capable d'analyser la date lors de la lecture du `csv`. Nous devons donc fournir le schéma de date en utilisant `to_datetime()`.
    1. Dans notre contexte, cette méthode prend deux arguments : `format` et `time_zone`.
    2. Comme nous analysons la date, le résultat remplacera la colonne d'origine `event_time`. Pour cela, on utilise `with_columns` associé à `alias`.
    3. Il ne reste plus qu'à créer des colonnes supplémentaires pour le jour, l'heure et la minute.

    - Parfois, utiliser `try_parse_dates=True` dans l'argument de `read_csv` fonctionne.
    """)
    return


@app.cell
def _(data, pl):
    # Conversion de la colonne event_time en type datetime
    data_parsed = data.with_columns(
        pl.col("event_time").str.to_datetime(
            format="%Y-%m-%d %H:%M:%S %Z",
            time_zone="UTC",
        ).alias("event_time")
    ).with_columns(
        pl.col("event_time").dt.day().alias("event_day"),
        pl.col("event_time").dt.hour().alias("event_hour"),
        pl.col("event_time").dt.minute().alias("event_minute"),
    )
    return (data_parsed,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Regardons la distribution des temporalités.
    """)
    return


@app.cell
def _(data_parsed, np, plt, sns):
    import matplotlib.units as munits
    import matplotlib.dates as mdates
    import datetime

    # Prettifies date formatting on the x-axis
    converter = mdates.ConciseDateConverter()
    munits.registry[np.datetime64] = converter
    munits.registry[datetime.date] = converter
    munits.registry[datetime.datetime] = converter

    print("Min date:", data_parsed["event_time"].min())
    print("Max date:", data_parsed["event_time"].max())

    plt.figure(figsize=(14, 9))
    sns.histplot(data_parsed["event_time"])
    plt.xlabel("Hour")
    plt.ylabel("Number of events")
    plt.title("Distribution of event counts on 2019-10-01", fontsize=17)
    plt.show()
    return


@app.cell
def _(data_parsed, pl):
    october_first_events = data_parsed.filter(
        pl.col("event_time").dt.strftime("%Y-%m-%d") == "2019-10-01"
    ).height

    october_projection = october_first_events * 31

    print(f"Events on October 1: {october_first_events:,}")
    print(f"Projected October events: {october_projection:,.0f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notre échantillon contient tous les événements survenus le 2019-10-01.

    **Nous nous attendons à un ordre de grandeur de 40 à 50 millions d'événements par mois**.

    Le jeu de données contient 1,24 million d'événements pour le 1er octobre. En supposant qu'il s'agisse d'une journée complète de données et que le trafic quotidien reste similaire tout au long du mois d'octobre, le volume mensuel projeté est de 38,6 millions d'événements, soit environ 40 millions. Cependant, il faut tenir compte des périodes de forte activité commerciale, par exemple le Black Friday ou la veille de Noël.
    (C'est ce que nous appelons l'ordre de grandeur.)

    Examinons à présent les types d'événements.
    """)
    return


@app.cell
def _(data_parsed):
    data_parsed["event_type"].unique()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Dans l'échantillon, trois événements sont observés.

    - `view` lorsqu'un utilisateur a vu la page d'un produit.
    - `cart` lorsqu'un utilisateur a ajouté un produit dans le panier.
    - `purchase` lorsqu'un utilisateur a acheté un produit.

    Bien évidemment, s'agissant d'un site E-Commerce, on s'attend à avoir une **sur-représentation** des événements de type `view` par rapport aux événements de type `purchase`.
    """)
    return


@app.cell
def _(data_parsed, np, pl, plt):
    events_type_counts = (
        data_parsed["event_type"]
        .drop_nulls()
        .value_counts(sort=True)
        .with_columns(
            (pl.col("count") / data_parsed.height).alias("proportion")
        )
    )

    fig, ax = plt.subplots(
        figsize=(12, 8),
        subplot_kw={"aspect": "equal"},
    )

    wedges, texts = ax.pie(
        events_type_counts["proportion"].to_numpy(),
        wedgeprops={"width": 0.4},
    )

    for wedge, (event_type, proportion) in zip(
        wedges,
        events_type_counts.select("event_type", "proportion").iter_rows(),
    ):
        angle = (wedge.theta1 + wedge.theta2) / 2
        y = np.sin(np.deg2rad(angle))
        x = np.cos(np.deg2rad(angle))
        side = 1 if x >= 0 else -1

        ax.annotate(
            f"{event_type} : {proportion:.2%}",
            xy=(x, y),
            xytext=(1.1 * side, 1.4 * y),
            fontsize=16,
            horizontalalignment="left" if side == 1 else "right",
        )

    ax.set_title("Proportion of event types in the sample", fontsize=18)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > ❓ Pourquoi ce graphique est important ?

    Si l'on souhaite se diriger vers une classification binaire qui va calculer la probabilité de finalisation d'achat d'un utilisateur, c'est très important de savoir à l'avance si le jeu de données sera *imbalanced*, c'est-à-dire qu'une des deux classes sera très majoritairement présente (99% vs 1%).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Statistiques sur les utilisateurs

    Il y a deux identifiants importants concernant les utilisateurs dans le jeu de données.

    - La colonne `user_id`, donne un identifiant **unique** pour un utilisateur.
    - La colonne `session_id`, au format UUID, donne l'identifiant **unique** d'une session utilisateur.

    <div class="alert alert-info">
        <p>Un <a href="https://fr.wikipedia.org/wiki/Universally_unique_identifier" target="_blank">UUID</a> est un identifiant qui utilise le temps pour s'assurer de l'unicité (au sens où il est très probable d'avoir exactement deux sessions qui débutent à la même milliseconde voire microseconde).</p>
    </div>

    La session utilisateur est un concept important à maîtriser ici : lorsqu'un utilisateur visite le site, une session est créée. Cette session est conservé tout le long du parcours utilisateur sur le site. Dès lors que l'utilisateur quitte la plateforme, au bout d'un certain temps, la session **est stoppée**.

    Par exemple, si l'utilisateur visite le site 3 fois en une seule journée, par exemple 10 minutes le matin, 5 minutes l'après-midi et 20 minutes le soir, alors trois sessions seront créées dans la journée.
    """)
    return


@app.cell
def _(data_parsed):
    print("Unique user count:", len(data_parsed["user_id"].unique()))
    print("Session count:", len(data_parsed["user_session"].unique()))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Nous avons $268 737$ sessions pour $190188$ utilisateurs : cela signifie qu'il y a une grande part d'utilisateurs qui n'ont qu'une seule session.

    Voyons quelle proportion d'utilisateurs n'ont qu'une seule session dans l'échantillon.
    """)
    return


@app.cell
def _(data_parsed, pl, plt):
    import matplotlib.ticker as mtick

    num_sessions_per_user = (
        data_parsed
        # pandas groupby excludes missing user IDs by default.
        .filter(pl.col("user_id").is_not_null())
        .group_by("user_id")
        .agg(
            pl.col("user_session").count().alias("session_count")
        )
        # Equivalent to value_counts() on the per-user counts.
        .group_by("session_count")
        .agg(pl.len().alias("num_users"))
        .sort("num_users", descending=True)
        .with_columns(
            (pl.col("num_users") / pl.col("num_users").sum())
            .alias("proportion")
        )
    )

    _n_bars = 12
    _plot_data = num_sessions_per_user.head(_n_bars)

    _fig, _ax = plt.subplots(figsize=(14, 9))

    _rects = _ax.bar(
        _plot_data["session_count"].to_numpy(),
        height=_plot_data["proportion"].to_numpy(),
    )

    for _rect in _rects:
        _height = _rect.get_height()
        _ax.annotate(
            f"{_height * 100:.2f}%",
            xy=(_rect.get_x() + _rect.get_width() / 2, _height),
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=16 * 10 / _n_bars,
            ha="center",
            va="bottom",
        )

    _ax.set_ylabel("Proportion of users")
    _ax.yaxis.set_major_formatter(mtick.PercentFormatter(1, 0))
    _ax.set_xticks(range(1, _n_bars + 1))
    _ax.set_xlabel("Number of sessions")
    _ax.set_title("Proportion of users by number of sessions", fontsize=16)

    plt.show()
    return (mtick,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Nous remarquons que plus de $70\%$ des utilisateurs ont au moins deux sessions dans l'échantillon : cela pourrait donc être intéressant **d'utiliser cette information** comme variable explicative par la suite.

    Combien de sessions ont-elles débouchées sur un achat d'un des produits visités ?
    """)
    return


@app.cell
def _(data_parsed, pl):
    data_purchase = data_parsed.with_columns(
        pl.when(pl.col("user_session").is_not_null())
        .then(
            (pl.col("event_type") == "purchase")
            .fill_null(False)
            .cast(pl.Int64)
            .max()
            .over("user_session")
        )
        .otherwise(None)
        .alias("purchased")
    )

    purchase_proportions = (
        data_purchase["purchased"]
        .drop_nulls()
        .value_counts(sort=True)
        .with_columns(
            (pl.col("count") / data_purchase.height).alias("proportion")
        )
        .select("purchased", "proportion")
    )

    purchase_proportions
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    C'est donc environ $10\%$ des sessions qui se terminent par au moins un achat d'un des produits visités. Cette statistique nous informe donc que le jeu de données **n'est pas déséquilibré** entre les deux classes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Statistiques sur les produits

    Intéressons-nous maintenant aux produits. Dans un DataFrame `data_categories`, nous allons calculer le nombre d'événements (vues, ajouts au panier et achats) par catégorie.
    """)
    return


@app.cell
def _(data_parsed, pl):
    data_categories = (
        data_parsed
        .with_columns(
            pl.col("category_code")
            .str.split(".")
            .list.first()
            .alias("category")
        )
        .filter(pl.col("category").is_not_null())
        .group_by("category")
        .agg(
            [
                (pl.col("event_type") == _event_type)
                .fill_null(False)
                .cast(pl.Int64)
                .sum()
                .alias(f"event_{_event_type}")
                for _event_type in ["view", "cart", "purchase"]
            ]
        )
        .sort("category")
        .select("event_view", "event_cart", "event_purchase", "category")
    )

    data_categories.head()
    return (data_categories,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pour savoir quelle sont les catégories les plus visitées, affichons les valeurs sur un diagramme en bâtons.
    """)
    return


@app.cell
def _(data_categories, plt):
    _fig, _ax = plt.subplots(figsize=(14, 9))

    _rects = _ax.barh(
        data_categories["category"].to_list(),
        width=data_categories["event_view"].to_numpy(),
    )

    for _rect in _rects:
        _width = _rect.get_width()
        _ax.annotate(
            f"{int(_width):,}",
            xy=(_width, _rect.get_y() + _rect.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            fontsize=11,
            ha="left",
            va="center",
        )

    _ax.set_ylabel("Category")
    _ax.set_xlabel("Number of views")
    _ax.set_title("Number of views by product category", fontsize=16)
    _ax.margins(x=0.15)

    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Ce que nous observons, c'est que la catégorie `electronics` est très majoritairement celle qui est la plus visitée, avec plus de 450 000 vues. En revanche, d'autres sont très peu visités comme `stationery` ou `medicine` avec moins de 500 vues sur toute la journée.

    Faisons la même chose pour les achats.
    """)
    return


@app.cell
def _(data_categories, plt):
    _fig, _ax = plt.subplots(figsize=(14, 9))

    _rects = _ax.barh(
        data_categories["category"].to_list(),
        width=data_categories["event_purchase"].to_numpy(),
    )

    for _rect in _rects:
        _width = _rect.get_width()
        _ax.annotate(
            f"{int(_width):,}",
            xy=(_width, _rect.get_y() + _rect.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            fontsize=11,
            ha="left",
            va="center",
        )

    _ax.set_ylabel("Category")
    _ax.set_xlabel("Number of purchases")
    _ax.set_title("Number of purchases by product category", fontsize=16)
    _ax.margins(x=0.15)

    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Sans surprises, les catégories ayant le plus de vues sont également celles où il y a le plus d'achats. Mais regardons les proportions achats / vues pour chaque catégorie.
    """)
    return


@app.cell
def _(data_categories, mtick, plt):
    _fig, _ax = plt.subplots(figsize=(14, 9))

    _rects = _ax.barh(
        data_categories["category"].to_list(),
        width=(
            data_categories["event_purchase"]
            / data_categories["event_view"]
        ).to_numpy(),
    )

    for _rect in _rects:
        _width = _rect.get_width()
        _ax.annotate(
            f"{_width:.2%}",
            xy=(_width, _rect.get_y() + _rect.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            fontsize=11,
            ha="left",
            va="center",
        )

    _ax.set_ylabel("Catégorie")
    _ax.set_xlabel("Ratio")
    _ax.xaxis.set_major_formatter(
        mtick.PercentFormatter(xmax=1, decimals=1)
    )
    _ax.set_title(
        "Ratio du nombre d'achats par nombre de vues",
        fontsize=16,
    )
    _ax.margins(x=0.15)

    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Étonnamment, alors qu'il y a beaucoup moins de visites pour les produits de catégorie `medicine` que ceux de catégorie `electronics` (ordre $\times 10000$), cette première enregistre la même proportion d'achats / vues que la deuxième.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ✔️ Conclusion

    Dorénavant, nous avons une idée plus claire sur les données que nous manipulons.

    - Le comportement des utilisateurs ne peut pas se résumer qu'à un seul événement.
    - Les interactions entre les variables semblent être élevées.

    > ➡️ À partir de cette connaissance, nous allons pouvoir mettre en place un premier algorithme avec <b>LightGBM</b>.
    """)
    return


if __name__ == "__main__":
    app.run()
