import sqlite3
import csv
import os
from pathlib import Path

#Author: Ishaan Mhatre 
#creates the databases from Eagle-I data 

#creates and connects to the outage database, if not already created.
def create_outagedb():
    #save database path into the data folder
    try:
        dirname = Path(__file__).resolve().parent
    except NameError:
        dirname = Path.getcwd()

    db_path = os.path.join(dirname, "outagesE1.db")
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

        #Do not rerun if the database already exsists 
        if(row_count > 0):
            return(print(f"Database already created with {row_count} rows, skipping execution."))

        #iterate over all years and entries and only include the tri-state 
        years = [2018, 2019, 2020, 2021, 2022]
        tristate = ["Connecticut", "New Jersey", "New York"]
        insert_data = "INSERT INTO outages (fips_code, county, state, customers_out, run_start_time) VALUES(?,?,?,?,?)"
        for year in range(2018, 2023):
            print(f"Current year: {year}")
            format_year = f"eaglei_outages_{year}.csv"
            filename = dirname / "raw_eagle1_csvs" / format_year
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
    finally:
        connection.close()

#create and connect to the coverage database, if not already created. 
def create_coveragedb():
    try:
        dirname = Path(__file__).resolve().parent
    except NameError:
        dirname = Path.getcwd()
    
    db_path = os.path.join(dirname, "coverageE1.db")
    connection = sqlite3.connect(db_path)
    print("Database Location:", db_path)

    #Create a cursor object for SQL queries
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
    #creating the table if it does not already exsist 
        cursor.execute(create_table)

        cursor.execute("SELECT COUNT(*) FROM coverage")
        row_count = cursor.fetchone()[0]
                
        if(row_count > 0):
            return(print(f"Database already created with {row_count} rows, skipping execution."))

    #setup correct file to be opened with csv
        filename = dirname / "raw_eagle1_csvs" / "coverage_history.csv"
        print(filename)
        with open(filename, "r", newline="", encoding="utf-8") as file:
            info = csv.reader(file)

        #SQL query to insert into the table
            insert_data = "INSERT INTO coverage (year, state, total_customers, min_covered, max_covered, min_pct_covered, max_pct_covered) VALUES(?, ?, ?, ?, ?, ?, ?)"

            cursor.executemany(insert_data, info)

    #SQL query
        select_tristate = "SELECT * FROM coverage WHERE state IN ('NJ', 'NY', 'CT')"
        observations = cursor.execute(select_tristate).fetchall()

    #sample output
        for i in range(0, 5):
            print(observations[i])

    #commit database changes
        connection.commit()
        print("Database succesfully created.")

    finally:
    #close connection 
        connection.close()
        
create_coveragedb()
create_outagedb()



