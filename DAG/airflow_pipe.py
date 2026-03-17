import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from sklearn.datasets import load_diabetes
from train_model import train

def download_data():
    data = load_diabetes()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    df.to_csv("diabetes_raw.csv", index=False)
    return True

def clear_data():
    df = pd.read_csv("diabetes_raw.csv")
    df = df.dropna()
    df.to_csv('df_clear.csv', index=False)
    return True

dag_diabetes = DAG(
    dag_id="train_diabetes_pipe",
    start_date=datetime(2026, 3, 4),
    max_active_tasks=4,
    schedule_interval=timedelta(minutes=60),
    max_active_runs=1,
    catchup=False,
)

download_task = PythonOperator(python_callable=download_data, task_id="download_diabetes", dag=dag_diabetes)
clear_task = PythonOperator(python_callable=clear_data,task_id="clear_diabetes",dag=dag_diabetes)
train_task = PythonOperator(python_callable=train, task_id="train_diabetes", dag=dag_diabetes)
download_task >> clear_task >> train_task
