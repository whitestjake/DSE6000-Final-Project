
from dash import Dash, dcc, html, Input, Output
import plotly.express as px
from pyspark.sql import SparkSession, functions as F

# Start Spark in local mode (uses your computer's cores)
spark = SparkSession.builder.appName("dash-app").master("local[*]").getOrCreate()

# Example data; replace with spark.read.csv("your_file.csv", header=True, inferSchema=True)
df = spark.createDataFrame(
    [("A", 2023, 10), ("A", 2024, 15), ("B", 2023, 7), ("B", 2024, 12)],
    ["category", "year", "value"],
)

# Do the heavy work in Spark ONCE, then hand a small result to pandas
summary = (
    df.groupBy("category", "year")
      .agg(F.sum("value").alias("total"))
      .toPandas()
)

app = Dash(__name__)
server = app.server  # needed later for deployment

app.layout = html.Div([
    html.H1("Dash + PySpark"),
    dcc.Dropdown(sorted(summary["category"].unique()), value="A", id="cat"),
    dcc.Graph(id="chart"),
])

@app.callback(Output("chart", "figure"), Input("cat", "value"))
def update(cat):
    d = summary[summary["category"] == cat]
    return px.bar(d, x="year", y="total", title=f"Totals for {cat}")

if __name__ == "__main__":
    app.run(debug=True)
