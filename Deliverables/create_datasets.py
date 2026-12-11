import sqlite3
import csv
from pathlib import Path
import os
import io
import time
import zipfile

#Make sure these libaries are installed before trying to run this file
import pandas as pd
import requests 
#

#This file is optional, and included if you are interested in producing the datasets from the raw files. 
#Make sure that all files from raw_eaglei_data.zip is extracted into the raw_eaglei_csvs folder before running this file.
#Due to the large size of the outage datasets, the first database might take a minimum of 5 minutes to create.

BASE_DIR = Path(__file__).resolve().parent

#creates and connects to the outage database, if not already created.
def create_outagedb():
    try:
        dirname = BASE_DIR
    except NameError:
        dirname = os.getcwd()

    #Obtain the correct path to save the dataset and read csv data
    db_path = dirname / "Datasets" / "outagesEI.db"
    csv_path = dirname / "raw_eaglei_csvs"

    #Connect to the database and create a cursor
    connection = sqlite3.connect(db_path)
    print("Database Location:", db_path)
    cursor = connection.cursor()


    try:
        #create table if it has not been done already
        create_table = '''CREATE TABLE IF NOT EXISTS outages
                          (id INTEGER PRIMARY KEY AUTOINCREMENT,
                          fips_code INTEGER NOT NULL,
                          county TEXT NOT NULL,
                          state TEXT NOT NULL,
                          customers_out INTEGER NOT NULL,
                          run_start_time BLOB NOT NULL);'''

        cursor.execute(create_table)

        cursor.execute("SELECT COUNT(*) FROM outages")
        row_count = cursor.fetchone()[0]

        #End execution early if the database already exsists 
        if(row_count > 0):
            return(print(f"Database already created with {row_count} rows, skipping execution."))



        #iterate over all years and entries and only include the tri-state 
        years = [2018, 2019, 2020, 2021, 2022]

        #Check that all eaglei csvs are in the correct folder before attempting to create the database
        for year in range(2018, 2023):
            format_year = f"eaglei_outages_{year}.csv"
            filename = csv_path / format_year
            if not filename.exists():
                raise FileNotFoundError(
                            f"{filename} does not exist. Please make sure you have extracted all files from raw_eaglei_csvs.zip into the raw_eaglei_csvs folder."
                        )
        tristate = ["Connecticut", "New Jersey", "New York"]
        insert_data = "INSERT INTO outages (fips_code, county, state, customers_out, run_start_time) VALUES(?,?,?,?,?)"
        print("Creating outage database. This process will take some time.\n")
        for year in range(2018, 2023):
            print(f"Current year: {year}")
            format_year = f"eaglei_outages_{year}.csv"
            filename = csv_path / format_year
            with open(filename, "r") as file:
                info = csv.DictReader(file)

                #filter to the tri-state area only 
                for row in info:
                    state = row["state"].strip()
                    if state in tristate:
                        cursor.execute(insert_data, (row["fips_code"], row["county"], state, row["customers_out"], row["run_start_time"])) 

        #commit after all years have been parsed           
        connection.commit()
        print("Data From all years entered.")

        print("\nOutage sample:")
        for row in cursor.execute("SELECT * FROM outages LIMIT 5").fetchall():
            print(row)
        print(f"Outage database succesfully saved at {db_path}")
    finally:
        connection.close()

#create and connect to the coverage database, if not already created. 
def create_coveragedb():
    try:
        dirname = BASE_DIR
    except NameError:
        dirname = os.getcwd()

    #Set the correct paths to create the database and read csv data
    db_path = dirname / "Datasets" / "coverageEI.db"
    csv_path = dirname / "raw_eaglei_csvs"

    #Connect to the database and create a cursor
    connection = sqlite3.connect(db_path)
    print("Database Location:", db_path)
    cursor = connection.cursor()

    try:
    #format of table and definition
        create_table = '''CREATE TABLE IF NOT EXISTS coverage(id INTEGER PRIMARY KEY AUTOINCREMENT,
                    year TEXT NOT NULL,
                    state TEXT NOT NULL,
                    total_customers INTEGER NOT NULL,
                    min_covered INTEGER NOT NULL,
                    max_covered INTEGER NOT NULL,
                    min_pct_covered REAL NOT NULL,
                    max_pct_covered REAL NOT NULL
                    );
                    '''
    #creating the table if it does not already exist 
        cursor.execute(create_table)

        cursor.execute("SELECT COUNT(*) FROM coverage")
        row_count = cursor.fetchone()[0]
                
        if(row_count > 0):
            return(print(f"Database already created with {row_count} rows, skipping execution."))

    #setup correct file to be opened with csv
        print("Creating coverage database.\n")
        filename = csv_path / "coverage_history.csv"
        if not filename.exists():
            raise FileNotFoundError(f"{filename} does not exist. Please make all files from raw_eaglei_csvs.zip were extracted into the raw_eaglei_csvs folder.")
        with open(filename, "r", newline="", encoding="utf-8") as file:
            info = csv.reader(file)

        #SQL query to insert into the table
            insert_data = "INSERT INTO coverage (year, state, total_customers, min_covered, max_covered, min_pct_covered, max_pct_covered) VALUES(?, ?, ?, ?, ?, ?, ?)"

            cursor.executemany(insert_data, info)

    #SQL query
        select_tristate = "SELECT * FROM coverage WHERE state IN ('NJ', 'NY', 'CT')"
        observations = cursor.execute(select_tristate).fetchall()

    #sample output
        print(f"Coverage database succesfully created at {db_path}\n")
        print("Printing sample observations.\n")

        for i in range(0, 5):
            print(observations[i])

    #commit database changes
        connection.commit()

    finally:
    #close connection 
        connection.close()

#gets daily weather for every US county from the Open-Meteo API and saves it in weather.db
def create_weatherdb():
    START_DATE = "2018-01-01"
    END_DATE = "2022-12-31"
    TEST_LIMIT = 5        #only do 5 counties as a test. Change to None to do ALL counties
    PAUSE_SECONDS = 1     #wait between API calls so we do not overload the free service

    CENSUS_ZIP_URL = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_Gaz_counties_national.zip"
    API_URL = "https://archive-api.open-meteo.com/v1/archive"

    try:
        dirname = BASE_DIR
    except NameError:
        dirname = os.getcwd()

    #set the correct paths to create the database and read csv data 
    db_path = dirname / "weather.db"
    counties_file = dirname / "census_counties.txt"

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

        print(f"Weather database succesfully created at {db_path}")

    finally:
        #always close the database, even if something above crashed
        connection.close()

#Creates the county-day dataset, matching outage and customer information from Eagle-I data to weather data. 
def clean_datasets():
    try:
        dirname = BASE_DIR
    except NameError:
        dirname = os.getcwd()

    #Use constants to represent file paths 
    OUTAGE_DB = dirname / "Datasets" / "outagesEI.db"
    COVERAGE_DB = dirname / "Datasets" / "coverageEI.db"
    OUTPUT_DIR = dirname / "Datasets" / "county_day_dataset.csv"


    #Catch errors in case this code is run without the Outage database
    if not OUTAGE_DB.exists():
        raise FileNotFoundError(
            f"{OUTAGE_DB} does not exist. Please make sure create_outagedb() ran without errors."
        )

    #SQL query to select the relevant information from the outage database 
    query = """
        SELECT
            substr(run_start_time, 1, 10) AS date,
            fips_code,
            county,
            state,
            CAST(SUM(customers_out) AS INTEGER) AS total_customers_out,
            CAST(MAX(customers_out) AS INTEGER) AS peak_customers_out,
            COUNT(*) AS observation_count,
            AVG(CAST(substr(run_start_time, 12, 2) AS INTEGER)) AS average_observation_hour
        FROM outages
        GROUP BY substr(run_start_time, 1, 10), fips_code, county, state
    """

    #Connect to the database and read the queried information into a dataframe 
    outage_connection = sqlite3.connect(OUTAGE_DB)
    data = pd.read_sql_query(query, outage_connection)

    #Seperate the date listing into more detailed temporal information
    data["date"] = pd.to_datetime(data["date"])
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["day_of_year"] = data["date"].dt.day_of_year
    data["day_of_week"] = data["date"].dt.day_of_week
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    #Get data for the seasons based on the month 
    conditions = [
        data["month"].isin([12, 1, 2]),
        data["month"].isin([3, 4, 5]),
        data["month"].isin([6, 7, 8]),
    ]
    data["season"] = pd.Series(
        pd.NA,
        index=data.index,
        dtype="object",
    )
    data.loc[conditions[0], "season"] = "Winter"
    data.loc[conditions[1], "season"] = "Spring"
    data.loc[conditions[2], "season"] = "Summer"
    data.loc[data["month"].isin([9, 10, 11]), "season"] = "Fall"

    outage_connection.close()

    #If the coverage database is not created, skip coverage features and return the csv
    if not COVERAGE_DB.exists():
        print("coverageE1.db was not found. Coverage features will be omitted.")
        data["total_customers"] = pd.NA
        data["max_pct_covered"] = pd.NA
        data.to_csv(OUTPUT_DIR, index=False)
        return(print(f"Cleaned csv without coverage feeatures saved to {OUTPUT_DIR}"))

    ##Read information from the coverage database into a dataframe
    state_codes = {"Connecticut": "CT", "New Jersey": "NJ", "New York": "NY"}
    coverage_connection = sqlite3.connect(COVERAGE_DB)
    coverage = pd.read_sql_query(                
                "SELECT year, state, total_customers, max_covered, max_pct_covered "
                "FROM coverage",
                coverage_connection,
                )
    #Use regex to extract the year from coverage information 
    coverage["coverage_year"] = coverage["year"].astype(str).str.extract(r"/(\d{2})$")[0]
    coverage["coverage_year"] = pd.to_numeric(coverage["coverage_year"], errors="coerce") + 2000

    #map the states to their state codes 
    coverage = coverage.rename(columns={"state": "state_code"})
    data["state_code"] = data["state"].map(state_codes)

    #Merge the coverage information with the rest of the cleaned dataFrame 
    data = data.merge(
        coverage,
        left_on=["state_code", "year"],
        right_on=["state_code", "coverage_year"],
        how="left",
    )
    data = data.drop(
        columns=["year_y", "state_code", "coverage_year"],
        errors="ignore",
    )
    data = data.rename(columns={"year_x": "year"})

    data.to_csv(OUTPUT_DIR, index=False)
    print(f"Cleaned csv saved to {OUTPUT_DIR}")
    coverage_connection.close()




def main():
    create_coveragedb()
    create_outagedb()
    create_weatherdb()
    clean_datasets()

if __name__ == "__main__":
    main()