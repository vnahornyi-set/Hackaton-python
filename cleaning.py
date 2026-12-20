"""Очищення даних City Pulse Lab.

Як підключити у своєму ноутбуці (після клітинки із завантаженням даних):

    REPO_RAW = "https://raw.githubusercontent.com/vnahornyi-set/Hackaton-python/main/"
    !wget -q -O cleaning.py {REPO_RAW}cleaning.py
    from cleaning import clean_parks, clean_subway, clean_restaurants, clean_population

    parks_c = clean_parks(parks)

    # метро з умовою доступності (з 14:00): передаємо другу таблицю
    accessibility = pd.read_csv(DATA_URL + "subway_accessibility.csv")
    subway_c = clean_subway(subway, accessibility)

Кожна функція отримує сиру таблицю (як її прочитав pd.read_csv) і повертає
очищену копію. Файли функції самі не читають і сиру таблицю не змінюють.

Звідки взялися правила й числа — показано в ноутбуці 01_cleaning_kyselov.ipynb.
"""
import json
import urllib.request

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Параметри
# ---------------------------------------------------------------------------
# Усі числа й списки лежать в одному файлі params.json у репозиторії команди.
# Щоб змінити умову, міняємо значення там, а не в коді функцій.
#
# Які параметри використовує очищення:
#   lat_min, lat_max, lon_min, lon_max - прямокутник навколо Нью-Йорка;
#                         точки поза ним вважаємо помилкою
#   max_acres           - найбільша можлива площа парку в акрах (найбільший
#                         парк міста має 2772); більші значення записані в м²
#   m2_in_acre          - скільки м² в одному акрі, для переведення
#   bad_park_types      - типи об'єктів, де подію не провести
#   only_active         - True: лишаємо тільки відкриті заклади
#   min_inspection_date - лишаємо заклади з інспекцією не раніше цієї дати;
#                         null у файлі означає «не фільтрувати»
#   fake_zipcode        - zipcode рядка-заглушки у файлі населення
#   require_ada         - умова з 14:00: true - враховуємо тільки станції
#                         метро, повністю доступні для людей на візках;
#                         false - усі станції, як було до зміни умов
REPO_RAW = "https://raw.githubusercontent.com/vnahornyi-set/Hackaton-python/main/"

PARAMS = json.loads(urllib.request.urlopen(REPO_RAW + "params.json").read())

# ---------------------------------------------------------------------------
# Назви районів
# ---------------------------------------------------------------------------
# У чотирьох файлах п'ять районів записані 29 способами: різний регістр,
# пробіли, скорочення, одруківка, однолітерні коди. Тут перелічені всі
# написання, які є в даних. Ключі - малими літерами без пробілів по краях,
# бо саме так fix_borough готує текст перед пошуком.
#
# Коди, які не очевидні:
#   x  - Bronx (так позначає район управління парків)
#   r  - Staten Island (округ Richmond)
#   k  - Brooklyn (округ Kings)
#   ny - Manhattan (округ New York)
BOROUGH_NAMES = {
    "manhattan": "Manhattan", "manhatan": "Manhattan", "m": "Manhattan", "ny": "Manhattan",
    "brooklyn": "Brooklyn", "bklyn": "Brooklyn", "bk": "Brooklyn", "b": "Brooklyn", "k": "Brooklyn",
    "queens": "Queens", "qns": "Queens", "q": "Queens",
    "bronx": "Bronx", "the bronx": "Bronx", "bx": "Bronx", "x": "Bronx",
    "staten island": "Staten Island", "staten is.": "Staten Island", "si": "Staten Island", "r": "Staten Island",
}


def fix_borough(col):
    """Зводить будь-яке написання району до однієї з п'яти назв.

    col - колонка borough. Приклад: " manhattan" -> "Manhattan", "X" -> "Bronx".
    Значення, якого немає в словнику (наприклад "0"), стає NaN.
    """
    return col.str.strip().str.lower().map(BOROUGH_NAMES)


def inside_nyc(df):
    """Для кожного рядка повертає True, якщо точка лежить у межах Нью-Йорка.

    Рядки без координат, з (0, 0) чи з координатами іншого міста дають False.
    """
    lat_ok = df["lat"].between(PARAMS["lat_min"], PARAMS["lat_max"])
    lon_ok = df["lon"].between(PARAMS["lon_min"], PARAMS["lon_max"])
    return lat_ok & lon_ok


# ---------------------------------------------------------------------------
# Парки
# ---------------------------------------------------------------------------
def clean_parks(df):
    """Очищає parks.csv. Було 2122 рядки, стає 1862."""
    # 61 рядок у файлі повторюється повністю
    df = df.drop_duplicates().copy()

    # у 42 парків район пропущений; перша літера park_id - це той самий код
    # району (M358 -> M), тому беремо її, а потім переводимо код у назву
    df["borough"] = df["borough"].fillna(df["park_id"].str[0])
    df["borough"] = fix_borough(df["borough"])

    # частина площ записана в м², а не в акрах: такі значення більші за
    # найбільший парк міста, їх ділимо на кількість м² в акрі
    in_m2 = df["acres"] > PARAMS["max_acres"]
    df.loc[in_m2, "acres"] = df.loc[in_m2, "acres"] / PARAMS["m2_in_acre"]

    # в одного парку waterfront порожній; порівняння з True дає False для
    # пропуску, і колонка стає звичайною True/False
    df["waterfront"] = df["waterfront"] == True

    # парк без координат не можна поставити на мапу
    df = df.dropna(subset=["lat", "lon"])

    # кладовища, дороги, службові території - не місце для події
    df = df[~df["type"].isin(PARAMS["bad_park_types"])]

    # площа в 21 парку лишається порожньою: справжнього числа ми не знаємо
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Метро
# ---------------------------------------------------------------------------
def clean_subway(df, accessibility=None):
    """Очищає subway_stations.csv.

    df            - сира таблиця станцій
    accessibility - сира таблиця subway_accessibility.csv; якщо її передати,
                    лишаються тільки станції з дозволеною доступністю

    Без accessibility: було 496 рядків, стає 493.
    З accessibility і require_ada = true: стає 164.
    """
    df = df.copy()

    # у Нью-Йорку широта близько 40.7, довгота близько -73.9. У 19 станцій
    # широта від'ємна - отже lat і lon записані навпаки, міняємо їх місцями.
    # Нові колонки рахуємо зі старих і лише потім записуємо, щоб перша заміна
    # не зіпсувала другу.
    swapped = df["lat"] < 0
    right_lat = np.where(swapped, df["lon"], df["lat"])
    right_lon = np.where(swapped, df["lat"], df["lon"])
    df["lat"] = right_lat
    df["lon"] = right_lon

    df["borough"] = fix_borough(df["borough"])

    # умова з 14:00: враховуються лише станції, доступні для людей на візках.
    # Таблиці з'єднуються за gtfs_stop_id; після з'єднання у станції
    # з'являється колонка ada: 0 - недоступна, 1 - повністю доступна,
    # 2 - доступна в одному напрямку. Якщо в параметрах require_ada = true,
    # лишаємо тільки рядки з ada = 1.
    # Робимо це до видалення повторів, бо доступність записана для кожного
    # gtfs_stop_id окремо. .get повертає None, якщо параметра немає, -
    # тоді фільтр не застосовується.
    if accessibility is not None:
        df = df.merge(accessibility[["gtfs_stop_id", "ada"]], on="gtfs_stop_id", how="left")
        if PARAMS.get("require_ada"):
            full_access = 1
            df = df[df["ada"] == full_access]

    # 3 станції записані двічі, по рядку на кожну лінію, з однаковими
    # координатами; для підрахунку «метро поруч» це одна точка
    df = df.drop_duplicates(subset="station_id")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Заклади
# ---------------------------------------------------------------------------
def clean_restaurants(df):
    """Очищає restaurants.csv. Було 31 506 рядків, стає 30 477."""
    df = df.copy()
    df["borough"] = fix_borough(df["borough"])

    # кухня не вказана у 4150 закладів; сам заклад існує, тому лишаємо його
    df["cuisine"] = df["cuisine"].fillna("Unknown")

    # дата 1900-01-01 стоїть у 4148 рядках і означає «інспекції ще не було»;
    # замінюємо її на порожню дату, заклад лишаємо
    df["last_inspection"] = pd.to_datetime(df["last_inspection"])
    no_inspection = df["last_inspection"].dt.year == 1900
    df.loc[no_inspection, "last_inspection"] = pd.NaT

    # 888 закладів без координат, з (0, 0) або з координатами інших міст;
    # де вони насправді, ми не знаємо, тому прибираємо
    df = df[inside_nyc(df)]

    # район "0" не розпізнається і стає NaN (усі такі рядки вже зникли на
    # попередньому кроці, цей рядок лишається як запобіжник)
    df = df.dropna(subset=["borough"])

    # закриті заклади не створюють активності біля парку
    if PARAMS["only_active"]:
        df = df[df["status"] == "active"]

    # за потреби лишаємо тільки заклади з інспекцією не раніше заданої дати;
    # .get повертає None, якщо такого параметра немає, - тоді не фільтруємо
    min_date = PARAMS.get("min_inspection_date")
    if min_date is not None:
        df = df[df["last_inspection"] >= min_date]

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Населення
# ---------------------------------------------------------------------------
def clean_population(df):
    """Очищає population_by_zip.csv. Було 178 рядків, стає 177."""
    # рядок із zipcode 99999, без назви зони і з населенням 0 - заглушка
    df = df[df["zipcode"] != PARAMS["fake_zipcode"]].copy()

    # населення записане текстом: "23,072", " 54,682 ". Прибираємо коми й
    # пробіли і перетворюємо на число; слово "unknown" при цьому стає NaN
    df["population"] = df["population"].str.replace(",", "").str.strip()
    df["population"] = pd.to_numeric(df["population"], errors="coerce")

    # у 4 зонах (усі в Queens) населення невідоме. Викинути зону не можна -
    # там живуть люди, тому ставимо медіану по своєму району
    borough_median = df.groupby("borough")["population"].transform("median")
    df["population"] = df["population"].fillna(borough_median)
    return df.reset_index(drop=True)
