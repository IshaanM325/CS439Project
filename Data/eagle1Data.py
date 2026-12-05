import sqlite3
import csv
import os

#test to import files using sqlite3

##function to test if table exists obtained from: https://www.geeksforgeeks.org/python/check-if-table-exists-in-sqlite-using-python/
def table_exists(connection, table_name):
    query = """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table'
          AND name = ? COLLATE NOCASE
        LIMIT 1
    """

    result = connection.execute(query, (table_name,)).fetchone()
    return result is not None



#create and connect to the database
connection = sqlite3.connect("eagle1.db")

#Create a cursor object for SQL queries
cursor = connection.cursor()

#format of table and definition
create_table = '''CREATE TABLE coverage(id INTEGER PRIMARY KEY AUTOINCREMENT,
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
if (not table_exists(connection, "coverage")):
    cursor.execute(create_table)

#setup correct file to be opened with csv
dirname = os.getcwd()
filename = os.path.join(dirname, r"Data\raw_eagle1_csvs\coverage_history.csv")
file = open(filename)
info = csv.reader(file)

#SQL query to insert into the table
insert_data = "INSERT INTO coverage (year, state, total_customers, min_covered, max_covered, min_pct_covered, max_pct_covered) VALUES(?, ?, ?, ?, ?, ?, ?)"

cursor.executemany(insert_data, info)

#SQL query
select_all = "SELECT * FROM coverage"
observations = cursor.execute(select_all).fetchall()

#sample output
for i in range(0, 5):
    print(observations[i])

#commit database changes
connection.commit()

#close connection 
connection.close()


