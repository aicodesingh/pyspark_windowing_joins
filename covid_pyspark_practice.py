"""
PySpark Practice: Window Functions and Joins using COVID-19 Data
Dataset: Our World in Data COVID-19 Dataset
Source: https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv

This script provides hands-on practice with:
- Window Functions (ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD, SUM, AVG)
- Left Joins
- Inner Joins
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, DateType, LongType

# =============================================================================
# SETUP: Initialize Spark Session
# =============================================================================

spark = SparkSession.builder \
    .appName("COVID-19 PySpark Practice") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

# =============================================================================
# LOAD DATA: Read COVID-19 Dataset
# =============================================================================

# Load the main COVID dataset
covid_data_url = "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv"

# Read CSV with inferred schema
covid_df = spark.read.csv(
    covid_data_url,
    header=True,
    inferSchema=True
)

# Show schema to understand the data
print("=" * 80)
print("COVID-19 Dataset Schema:")
print("=" * 80)
covid_df.printSchema()

# Show sample data
print("\nSample Data:")
covid_df.select("iso_code", "continent", "location", "date",
                "total_cases", "new_cases", "total_deaths", "new_deaths",
                "population").show(5, truncate=False)

# =============================================================================
# DATA PREPARATION: Create Additional DataFrames for Join Practice
# =============================================================================

# Create a country info DataFrame (for join practice)
country_info_df = covid_df.select(
    "iso_code",
    "location",
    "continent",
    "population",
    "population_density",
    "median_age",
    "gdp_per_capita",
    "human_development_index"
).dropDuplicates(["iso_code"]).filter(F.col("continent").isNotNull())

print("\n" + "=" * 80)
print("Country Info DataFrame (for joins):")
print("=" * 80)
country_info_df.show(10)

# Create a continent summary DataFrame
continent_df = covid_df.filter(F.col("continent").isNotNull()) \
    .groupBy("continent") \
    .agg(
        F.countDistinct("location").alias("num_countries"),
        F.sum("population").alias("total_population")
    )

print("\nContinent Summary DataFrame:")
continent_df.show()

# Filter to get actual country data (exclude continents and world aggregates)
countries_df = covid_df.filter(
    (F.col("continent").isNotNull()) &
    (~F.col("iso_code").startswith("OWID_"))
)

# =============================================================================
# SECTION 1: WINDOW FUNCTIONS
# =============================================================================

print("\n" + "=" * 80)
print("SECTION 1: WINDOW FUNCTIONS")
print("=" * 80)

# -----------------------------------------------------------------------------
# 1.1 ROW_NUMBER: Assign sequential numbers within partitions
# -----------------------------------------------------------------------------
print("\n--- 1.1 ROW_NUMBER: Daily ranking of cases by country ---")

# Window specification: partition by location, order by date
window_by_location = Window.partitionBy("location").orderBy("date")

# Add row number for each day within each country
row_number_df = countries_df.select(
    "location", "date", "new_cases"
).withColumn(
    "day_number",
    F.row_number().over(window_by_location)
)

row_number_df.filter(F.col("location") == "United States").show(10)

# -----------------------------------------------------------------------------
# 1.2 RANK and DENSE_RANK: Ranking with ties
# -----------------------------------------------------------------------------
print("\n--- 1.2 RANK & DENSE_RANK: Top 10 countries by total cases (latest) ---")

# Get the latest data for each country
latest_date = countries_df.agg(F.max("date")).collect()[0][0]

latest_data_df = countries_df.filter(F.col("date") == latest_date)

# Window for global ranking
window_global = Window.orderBy(F.desc("total_cases"))

# Add rankings
ranking_df = latest_data_df.select(
    "location", "total_cases", "total_deaths"
).withColumn(
    "rank",
    F.rank().over(window_global)
).withColumn(
    "dense_rank",
    F.dense_rank().over(window_global)
)

ranking_df.filter(F.col("rank") <= 10).show(10)

# -----------------------------------------------------------------------------
# 1.3 LAG and LEAD: Compare with previous/next values
# -----------------------------------------------------------------------------
print("\n--- 1.3 LAG & LEAD: Daily case change comparison ---")

# Calculate day-over-day change using LAG
lag_lead_df = countries_df.select(
    "location", "date", "new_cases"
).filter(
    F.col("location") == "India"
).withColumn(
    "previous_day_cases",
    F.lag("new_cases", 1).over(window_by_location)
).withColumn(
    "next_day_cases",
    F.lead("new_cases", 1).over(window_by_location)
).withColumn(
    "day_over_day_change",
    F.col("new_cases") - F.col("previous_day_cases")
).withColumn(
    "pct_change",
    F.when(F.col("previous_day_cases") > 0,
           (F.col("new_cases") - F.col("previous_day_cases")) / F.col("previous_day_cases") * 100
    ).otherwise(None)
)

lag_lead_df.filter(F.col("new_cases").isNotNull()).show(15)

# -----------------------------------------------------------------------------
# 1.4 Running Totals (Cumulative Sum)
# -----------------------------------------------------------------------------
print("\n--- 1.4 Running Total: Cumulative cases over time ---")

# Window for running total (unbounded preceding to current row)
window_running = Window.partitionBy("location").orderBy("date").rowsBetween(
    Window.unboundedPreceding, Window.currentRow
)

running_total_df = countries_df.select(
    "location", "date", "new_cases"
).filter(
    F.col("location") == "Germany"
).withColumn(
    "cumulative_cases",
    F.sum("new_cases").over(window_running)
)

running_total_df.filter(F.col("new_cases").isNotNull()).show(15)

# -----------------------------------------------------------------------------
# 1.5 Moving Average (Rolling Window)
# -----------------------------------------------------------------------------
print("\n--- 1.5 Moving Average: 7-day rolling average of new cases ---")

# Window for 7-day moving average (6 preceding rows + current row)
window_rolling_7day = Window.partitionBy("location").orderBy("date").rowsBetween(-6, 0)

moving_avg_df = countries_df.select(
    "location", "date", "new_cases"
).filter(
    F.col("location") == "Brazil"
).withColumn(
    "cases_7day_avg",
    F.round(F.avg("new_cases").over(window_rolling_7day), 2)
).withColumn(
    "cases_7day_sum",
    F.sum("new_cases").over(window_rolling_7day)
)

moving_avg_df.filter(F.col("new_cases").isNotNull()).show(15)

# -----------------------------------------------------------------------------
# 1.6 PERCENT_RANK and NTILE
# -----------------------------------------------------------------------------
print("\n--- 1.6 PERCENT_RANK & NTILE: Percentile ranking ---")

# Window for percentile calculations
window_percentile = Window.orderBy(F.desc("total_cases"))

percentile_df = latest_data_df.select(
    "location", "total_cases", "population"
).filter(
    F.col("total_cases").isNotNull()
).withColumn(
    "percent_rank",
    F.round(F.percent_rank().over(window_percentile), 4)
).withColumn(
    "quartile",
    F.ntile(4).over(window_percentile)
).withColumn(
    "decile",
    F.ntile(10).over(window_percentile)
)

percentile_df.show(20)

# -----------------------------------------------------------------------------
# 1.7 FIRST_VALUE and LAST_VALUE
# -----------------------------------------------------------------------------
print("\n--- 1.7 FIRST_VALUE & LAST_VALUE: First and last case counts ---")

window_first_last = Window.partitionBy("location").orderBy("date").rowsBetween(
    Window.unboundedPreceding, Window.unboundedFollowing
)

first_last_df = countries_df.select(
    "location", "date", "total_cases"
).filter(
    (F.col("location").isin("France", "Spain", "Italy")) &
    (F.col("total_cases").isNotNull())
).withColumn(
    "first_recorded_cases",
    F.first("total_cases").over(window_first_last)
).withColumn(
    "latest_total_cases",
    F.last("total_cases").over(window_first_last)
)

# Show latest row per country
first_last_df.filter(F.col("date") == latest_date).show()

# =============================================================================
# SECTION 2: JOIN OPERATIONS
# =============================================================================

print("\n" + "=" * 80)
print("SECTION 2: JOIN OPERATIONS")
print("=" * 80)

# -----------------------------------------------------------------------------
# 2.1 INNER JOIN: Country data with continent info
# -----------------------------------------------------------------------------
print("\n--- 2.1 INNER JOIN: Daily data with country demographics ---")

# Prepare a slimmed down daily data
daily_cases_df = countries_df.select(
    "iso_code", "location", "date", "new_cases", "new_deaths"
).filter(
    F.col("date") == latest_date
)

# Country demographics
demographics_df = country_info_df.select(
    "iso_code",
    "population",
    "median_age",
    "gdp_per_capita"
).withColumnRenamed("iso_code", "country_code")

# Inner Join - only countries present in both DataFrames
inner_join_df = daily_cases_df.join(
    demographics_df,
    daily_cases_df.iso_code == demographics_df.country_code,
    "inner"
).select(
    "location", "date", "new_cases", "new_deaths",
    "population", "median_age", "gdp_per_capita"
).withColumn(
    "cases_per_million",
    F.round(F.col("new_cases") / F.col("population") * 1000000, 2)
)

print("Inner Join Result (countries with both daily data and demographics):")
inner_join_df.show(10)
print(f"Total rows after inner join: {inner_join_df.count()}")

# -----------------------------------------------------------------------------
# 2.2 LEFT JOIN: Include all countries even without demographics
# -----------------------------------------------------------------------------
print("\n--- 2.2 LEFT JOIN: All daily data, with demographics where available ---")

# Create a subset of demographics (simulate missing data for some countries)
partial_demographics_df = demographics_df.filter(
    F.col("gdp_per_capita") > 10000  # Only "wealthy" countries
)

# Left Join - keep all daily data
left_join_df = daily_cases_df.join(
    partial_demographics_df,
    daily_cases_df.iso_code == partial_demographics_df.country_code,
    "left"
).select(
    "location", "date", "new_cases",
    "population", "gdp_per_capita"
)

print("Left Join Result (all countries, GDP only for wealthy nations):")
left_join_df.orderBy(F.desc("new_cases")).show(15)

# Count nulls from left join
null_count = left_join_df.filter(F.col("gdp_per_capita").isNull()).count()
print(f"Countries without GDP data (nulls from left join): {null_count}")

# -----------------------------------------------------------------------------
# 2.3 LEFT JOIN with Continent Aggregates
# -----------------------------------------------------------------------------
print("\n--- 2.3 LEFT JOIN: Country data with continent statistics ---")

# Calculate continent-level statistics
continent_stats_df = countries_df.filter(
    F.col("date") == latest_date
).groupBy("continent").agg(
    F.sum("new_cases").alias("continent_new_cases"),
    F.sum("total_cases").alias("continent_total_cases"),
    F.avg("new_cases").alias("continent_avg_cases")
)

# Left join daily country data with continent aggregates
country_continent_df = daily_cases_df.join(
    continent_stats_df,
    countries_df.continent == continent_stats_df.continent,
    "left"
).select(
    daily_cases_df.location,
    daily_cases_df.new_cases,
    continent_stats_df.continent,
    "continent_new_cases",
    "continent_avg_cases"
).withColumn(
    "pct_of_continent",
    F.round(F.col("new_cases") / F.col("continent_new_cases") * 100, 2)
)

print("Country contribution to continent totals:")
country_continent_df.orderBy(F.desc("pct_of_continent")).show(15)

# -----------------------------------------------------------------------------
# 2.4 Multiple Joins: Combining several DataFrames
# -----------------------------------------------------------------------------
print("\n--- 2.4 Multiple Joins: Full analysis DataFrame ---")

# Create vaccination summary
vaccination_df = countries_df.filter(
    F.col("date") == latest_date
).select(
    "iso_code",
    "people_vaccinated",
    "people_fully_vaccinated",
    "total_boosters"
).withColumnRenamed("iso_code", "vax_iso_code")

# Chain multiple joins
full_analysis_df = daily_cases_df \
    .join(
        demographics_df,
        daily_cases_df.iso_code == demographics_df.country_code,
        "left"
    ) \
    .join(
        vaccination_df,
        daily_cases_df.iso_code == vaccination_df.vax_iso_code,
        "left"
    ) \
    .select(
        "location",
        "new_cases",
        "new_deaths",
        "population",
        "gdp_per_capita",
        "people_fully_vaccinated"
    ) \
    .withColumn(
        "vaccination_rate",
        F.round(F.col("people_fully_vaccinated") / F.col("population") * 100, 2)
    )

print("Multi-join analysis (cases, demographics, vaccinations):")
full_analysis_df.orderBy(F.desc("new_cases")).show(15)

# =============================================================================
# SECTION 3: COMBINING WINDOW FUNCTIONS WITH JOINS
# =============================================================================

print("\n" + "=" * 80)
print("SECTION 3: COMBINING WINDOW FUNCTIONS WITH JOINS")
print("=" * 80)

# -----------------------------------------------------------------------------
# 3.1 Rank countries within their continent
# -----------------------------------------------------------------------------
print("\n--- 3.1 Rank countries within their continent by total cases ---")

window_by_continent = Window.partitionBy("continent").orderBy(F.desc("total_cases"))

continent_ranking_df = latest_data_df.select(
    "continent", "location", "total_cases", "population"
).filter(
    F.col("continent").isNotNull()
).withColumn(
    "rank_in_continent",
    F.rank().over(window_by_continent)
).withColumn(
    "pct_rank_in_continent",
    F.round(F.percent_rank().over(window_by_continent) * 100, 2)
)

# Show top 3 countries per continent
print("Top 3 countries by cases in each continent:")
continent_ranking_df.filter(F.col("rank_in_continent") <= 3).orderBy(
    "continent", "rank_in_continent"
).show(30)

# -----------------------------------------------------------------------------
# 3.2 Compare each country to continent average
# -----------------------------------------------------------------------------
print("\n--- 3.2 Compare countries to their continent average ---")

# Calculate continent averages
continent_avg_df = latest_data_df.filter(
    F.col("continent").isNotNull()
).groupBy("continent").agg(
    F.avg("total_cases").alias("continent_avg_cases"),
    F.avg("total_deaths").alias("continent_avg_deaths")
)

# Join and compare
comparison_df = latest_data_df.select(
    "continent", "location", "total_cases", "total_deaths"
).join(
    continent_avg_df,
    "continent",
    "inner"
).withColumn(
    "cases_vs_avg",
    F.round((F.col("total_cases") - F.col("continent_avg_cases")) / F.col("continent_avg_cases") * 100, 2)
).withColumn(
    "above_average",
    F.when(F.col("total_cases") > F.col("continent_avg_cases"), "Yes").otherwise("No")
)

print("Countries compared to their continent average:")
comparison_df.select(
    "continent", "location", "total_cases",
    "continent_avg_cases", "cases_vs_avg", "above_average"
).orderBy("continent", F.desc("cases_vs_avg")).show(20)

# =============================================================================
# PRACTICE EXERCISES
# =============================================================================

print("\n" + "=" * 80)
print("PRACTICE EXERCISES - Try these yourself!")
print("=" * 80)

print("""
WINDOW FUNCTION EXERCISES:

1. Calculate the 14-day moving average of new deaths for each country

2. Use LAG to find the week-over-week change in cases (compare to 7 days ago)

3. Rank countries by death rate (total_deaths/total_cases) within each continent

4. Find the date when each country reached 1 million total cases using FIRST_VALUE

5. Calculate the running percentage of total cases attributed to each country globally


JOIN EXERCISES:

1. Create an inner join between vaccination data and case fatality rates

2. Left join to find countries that have case data but no vaccination data

3. Join daily data with monthly aggregates to compare daily vs monthly trends

4. Create a self-join to compare each country's current cases to their peak cases

5. Join multiple DataFrames to create a comprehensive country dashboard


COMBINED EXERCISES:

1. Rank countries by vaccination rate within income groups (using GDP buckets)

2. Calculate each country's share of their continent's new cases over a 30-day window

3. Use window functions after joining to find the fastest-growing countries by continent

4. Create a time-series analysis showing rank changes over the past 6 months
""")

# =============================================================================
# SECTION 4: HIGH-ATTENDANCE PERIODS QUERY
# =============================================================================

print("\n" + "=" * 80)
print("SECTION 4: HIGH-ATTENDANCE PERIODS QUERY")
print("=" * 80)

# -----------------------------------------------------------------------------
# Sample visitor attendance data
# Table schema: id (PK), event_date (NOT NULL), no_of_visitors
# -----------------------------------------------------------------------------

# Create sample data for the visitor attendance table
visitor_data = [
    (1, "2024-01-01", 50),
    (2, "2024-01-02", 120),
    (3, "2024-01-03", 150),
    (4, "2024-01-04", 180),
    (5, "2024-01-06", 200),  # Note: dates are not consecutive but IDs are
    (6, "2024-01-07", 90),
    (7, "2024-01-08", 110),
    (8, "2024-01-09", 130),
    (9, "2024-01-10", 140),
    (10, "2024-01-11", 80),
]

visitor_df = spark.createDataFrame(visitor_data, ["id", "event_date", "no_of_visitors"])

print("\nVisitor Attendance Data:")
visitor_df.show()

# -----------------------------------------------------------------------------
# High-Attendance Period Query
# A high-attendance period: 3 consecutive IDs with > 100 visitors each
# -----------------------------------------------------------------------------

print("\n--- High-Attendance Periods (3+ consecutive IDs with > 100 visitors) ---")

# Define window ordered by id
window_by_id = Window.orderBy("id")

# Use LAG and LEAD to check adjacent rows by id
# A row is part of a high-attendance period if:
# 1. Current, next, and next+1 all have > 100 visitors (start of sequence), OR
# 2. Previous, current, and next all have > 100 visitors (middle of sequence), OR
# 3. Previous-1, previous, and current all have > 100 visitors (end of sequence)

high_attendance_df = visitor_df.withColumn(
    "prev_2_visitors", F.lag("no_of_visitors", 2).over(window_by_id)
).withColumn(
    "prev_1_visitors", F.lag("no_of_visitors", 1).over(window_by_id)
).withColumn(
    "next_1_visitors", F.lead("no_of_visitors", 1).over(window_by_id)
).withColumn(
    "next_2_visitors", F.lead("no_of_visitors", 2).over(window_by_id)
).withColumn(
    "is_high_attendance",
    # Check if this row is part of any 3-consecutive high-attendance sequence
    (
        # Start of sequence: current, next, next+1 all > 100
        ((F.col("no_of_visitors") > 100) &
         (F.col("next_1_visitors") > 100) &
         (F.col("next_2_visitors") > 100))
        |
        # Middle of sequence: prev, current, next all > 100
        ((F.col("prev_1_visitors") > 100) &
         (F.col("no_of_visitors") > 100) &
         (F.col("next_1_visitors") > 100))
        |
        # End of sequence: prev-1, prev, current all > 100
        ((F.col("prev_2_visitors") > 100) &
         (F.col("prev_1_visitors") > 100) &
         (F.col("no_of_visitors") > 100))
    )
)

# Filter and select only the high-attendance periods
result_df = high_attendance_df.filter(
    F.col("is_high_attendance") == True
).select(
    "id", "event_date", "no_of_visitors"
).orderBy("id")

print("High-Attendance Periods Result:")
result_df.show()

# =============================================================================
# CLEANUP
# =============================================================================

# Uncomment to stop Spark session when done
# spark.stop()

print("\n" + "=" * 80)
print("Practice session complete! Modify the queries above to explore further.")
print("=" * 80)
