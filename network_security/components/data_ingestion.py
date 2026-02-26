from network_security.exception.exception import NetworkSecurityException
from network_security.logging.logger import logging
from network_security.entity.config_entity import DataIngestionConfig
from network_security.entity.artifact_entity import DataIngestionArtifact

import os
import sys
import json
import numpy as np
import pandas as pd
import pymongo
from bson import ObjectId
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv

load_dotenv()

MONGO_DB_URL = os.getenv("MONGO_DB_URL")


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        try:
            self.data_ingestion_config = data_ingestion_config
            self.metadata_file_path = os.path.join(
                os.getcwd(), "artifacts", "ingestion_metadata.json"
            )
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # ---------------------------------------
    # Metadata Handling (High Watermark)
    # ---------------------------------------

    def get_last_processed_id(self):
        try:
            if not os.path.exists(self.metadata_file_path):
                return None

            with open(self.metadata_file_path, "r") as f:
                data = json.load(f)
                return data.get("last_processed_id")
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def update_last_processed_id(self, last_id):
        try:
            os.makedirs(os.path.dirname(self.metadata_file_path), exist_ok=True)

            with open(self.metadata_file_path, "w") as f:
                json.dump({"last_processed_id": str(last_id)}, f)

        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # ---------------------------------------
    # Mongo Export (Incremental)
    # ---------------------------------------

    def export_collection_as_dataframe(self):
        """
        Export only NEW data from MongoDB based on _id high watermark
        """
        try:
            database_name = self.data_ingestion_config.database_name
            collection_name = self.data_ingestion_config.collection_name

            self.mongo_client = pymongo.MongoClient(MONGO_DB_URL)
            collection = self.mongo_client[database_name][collection_name]

            last_processed_id = self.get_last_processed_id()

            if last_processed_id:
                logging.info(f"Fetching records after _id: {last_processed_id}")
                query = {"_id": {"$gt": ObjectId(last_processed_id)}}
            else:
                logging.info("No previous metadata found. Fetching all records.")
                query = {}

            cursor = collection.find(query)
            data = list(cursor)

            if len(data) == 0:
                logging.info("No new records found in MongoDB.")
                return pd.DataFrame()

            df = pd.DataFrame(data)

            # Update latest processed _id
            max_id = df["_id"].max()
            self.update_last_processed_id(max_id)

            if "_id" in df.columns:
                df.drop(columns=["_id"], inplace=True)

            df.replace({"na": np.nan}, inplace=True)

            logging.info(f"Fetched {len(df)} new records from MongoDB")

            return df

        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # ---------------------------------------
    # Feature Store Handling (Append Mode)
    # ---------------------------------------

    def export_data_into_feature_store(self, dataframe: pd.DataFrame):
        try:
            if dataframe.empty:
                logging.info("No new data to export to feature store.")
                return dataframe

            feature_store_file_path = (
                self.data_ingestion_config.feature_store_file_path
            )

            dir_path = os.path.dirname(feature_store_file_path)
            os.makedirs(dir_path, exist_ok=True)

            # Append if file exists
            if os.path.exists(feature_store_file_path):
                dataframe.to_csv(
                    feature_store_file_path,
                    mode="a",
                    index=False,
                    header=False,
                )
                logging.info("Appended new data to feature store.")
            else:
                dataframe.to_csv(
                    feature_store_file_path,
                    index=False,
                    header=True,
                )
                logging.info("Created new feature store file.")

            return dataframe

        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # ---------------------------------------
    # Train Test Split
    # ---------------------------------------

    def split_data_as_train_test(self, dataframe: pd.DataFrame):
        try:
            if dataframe.empty:
                logging.info("Skipping train-test split (no new data).")
                return

            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.train_test_split_ratio,
            )

            logging.info("Performed train-test split")

            dir_path = os.path.dirname(
                self.data_ingestion_config.training_file_path
            )
            os.makedirs(dir_path, exist_ok=True)

            train_set.to_csv(
                self.data_ingestion_config.training_file_path,
                index=False,
                header=True,
            )

            test_set.to_csv(
                self.data_ingestion_config.testing_file_path,
                index=False,
                header=True,
            )

            logging.info("Exported train and test files")

        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # ---------------------------------------
    # Main Ingestion Trigger
    # ---------------------------------------

    def initiate_data_ingestion(self):
        try:
            dataframe = self.export_collection_as_dataframe()

            if dataframe.empty:
                logging.info("No new data available. Ingestion skipped.")
                return None

            dataframe = self.export_data_into_feature_store(dataframe)

            self.split_data_as_train_test(dataframe)

            dataingestionartifact = DataIngestionArtifact(
                trained_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path,
            )

            logging.info("Data Ingestion Completed Successfully")

            return dataingestionartifact

        except Exception as e:
            raise NetworkSecurityException(e, sys)
