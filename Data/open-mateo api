import sqlite3
import csv
import os
import io
import time
import zipfile
import requests   # if you get an error here, run: python -m pip install requests

#gets daily weather for every US county from the Open-Meteo API and saves it in weather.db

# ---------------- SETTINGS ----------------
START_DATE = "2018-01-01"
END_DATE = "2022-12-31"
TEST_LIMIT = 5        #only do 5 counties as a test. Change to None to do ALL counties
PAUSE_SECONDS = 1     #wait between API calls so we do not overload the free service

CENSUS_ZIP_URL = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_Gaz_counties_national.zip"
API_URL = "https://archive-api.open-meteo.com/v1/archive"

#find the folder this script is saved in (works on any computer, including a teammate's)
try:
    dirname = os.path.dirname(os.path.abspath(__file__))
except NameError:
    dirname = os.getcwd()   #used if this is pasted into a notebook instead

db_path = os.path.join(dirname, "weather.db")
counties_file = os.path.join(dirname, "census_counties.txt")

#create and connect to the database
connection = sqlite3.connect(db_path)
cursor = connection.cursor()

try:
    # ================= STEP 1: county coordinates from the Census =================
    #download the Census county file once (if we do not have it already)
    if not os.path.exists(counties_file):
        print("Downloading county coordinates from the Census Bureau...")
        response = requests.get(CENSUS_ZIP_URL, timeout=60)
        if response.status_code != 200:
            print("Could not download the Census file. Status:", response.status_code)
            raise SystemExit
        zip_file = zipfile.ZipFile(io.BytesIO(response.content))
        for name in zip_file.namelist():
            if name.lower().endswith(".txt"):
                text_data = zip_file.read(name)
                out = open(counties_file, "wb")
                out.write(text_data)
                out.close()
                break
        print("Saved", counties_file)

    cursor.execute('''CREATE TABLE IF NOT EXISTS counties(
                    geoid TEXT PRIMARY KEY,
                    state TEXT,
                    name TEXT,
                    lat REAL,
                    lon REAL
                    );''')
    cursor.execute("DELETE FROM counties")

    #the file is tab-delimited in some years and pipe-delimited in others, so check
    file = open(counties_file, encoding="latin-1")
    first_line = file.readline()
    file.seek(0)
    if "|" in first_line:
        delimiter = "|"
    else:
        delimiter = "\t"

    reader = csv.DictReader(file, delimiter=delimiter)
    reader.fieldnames = [name.strip() for name in reader.fieldnames]   #remove stray spaces in column names
    print("Census file columns:", reader.fieldnames)

    county_rows = []
    for row in reader:
        county_rows.append((row["GEOID"].strip(), row["USPS"].strip(), row["NAME"].strip(),
                            float(row["INTPTLAT"]), float(row["INTPTLONG"])))
    file.close()

    cursor.executemany("INSERT INTO counties (geoid, state, name, lat, lon) VALUES (?, ?, ?, ?, ?)", county_rows)
    connection.commit()
    print("Counties loaded:", len(county_rows))

    # ================= STEP 2: weather from the Open-Meteo API =================
    cursor.execute('''CREATE TABLE IF NOT EXISTS weather(
                    geoid TEXT NOT NULL,
                    date TEXT NOT NULL,
                    temp_max REAL,
                    temp_min REAL,
                    precip_sum REAL,
                    wind_max REAL,
                    gust_max REAL,
                    PRIMARY KEY (geoid, date)
                    );''')
    connection.commit()

    def get_weather(lat, lon):
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max,wind_gusts_10m_max",
            "timezone": "GMT"   #GMT so the days line up with the EAGLE-I timestamps (which are UTC)
        }
        for attempt in range(3):
            try:
                response = requests.get(API_URL, params=params, timeout=60)
                if response.status_code == 200:
                    return response.json()
                print("   API error:", response.status_code, response.text[:200])
            except requests.exceptions.RequestException as error:
                print("   Request problem:", error)
            time.sleep(30)   #wait a bit and try again
        return None

    #all counties, minus the ones we already downloaded (so you can stop and restart safely)
    all_counties = cursor.execute("SELECT geoid, name, state, lat, lon FROM counties ORDER BY geoid").fetchall()
    already_done = set()
    for row in cursor.execute("SELECT DISTINCT geoid FROM weather").fetchall():
        already_done.add(row[0])

    todo = []
    for county in all_counties:
        if county[0] not in already_done:
            todo.append(county)

    if TEST_LIMIT is not None:
        todo = todo[:TEST_LIMIT]

    print("\nCounties to download weather for:", len(todo))

    insert_weather = "INSERT OR REPLACE INTO weather (geoid, date, temp_max, temp_min, precip_sum, wind_max, gust_max) VALUES (?, ?, ?, ?, ?, ?, ?)"

    number = 0
    for county in todo:
        number = number + 1
        geoid = county[0]
        print(number, "of", len(todo), "-", county[1], county[2])

        data = get_weather(county[3], county[4])
        if data is None:
            print("   skipped (will be retried next time you run this)")
            continue

        daily = data["daily"]
        weather_rows = []
        for i in range(len(daily["time"])):
            weather_rows.append((geoid, daily["time"][i],
                                 daily["temperature_2m_max"][i],
                                 daily["temperature_2m_min"][i],
                                 daily["precipitation_sum"][i],
                                 daily["wind_speed_10m_max"][i],
                                 daily["wind_gusts_10m_max"][i]))

        cursor.executemany(insert_weather, weather_rows)
        connection.commit()   #save after every county
        time.sleep(PAUSE_SECONDS)

    print("\nWeather sample:")
    for row in cursor.execute("SELECT * FROM weather LIMIT 5").fetchall():
        print(row)

finally:
    #always close the database, even if something above crashed
    connection.close()
