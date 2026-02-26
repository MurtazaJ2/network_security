import random
from pymongo import MongoClient
import os

# 🔹 MongoDB Atlas Connection

client = MongoClient("mongodb+srv://murtuzajambughoda_db_user:Murtaza22@cluster0.auogi2p.mongodb.net/?appName=Cluster0")

db = client["Murtaza"]
collection = db["NetworkData"]

# 🔹 Feature list (same as yours)
features = [
    "having_IP_Address", "URL_Length", "Shortining_Service",
    "having_At_Symbol", "double_slash_redirecting", "Prefix_Suffix",
    "having_Sub_Domain", "SSLfinal_State", "Domain_registeration_length",
    "Favicon", "port", "HTTPS_token", "Request_URL", "URL_of_Anchor",
    "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL",
    "Redirect", "on_mouseover", "RightClick", "popUpWidnow",
    "Iframe", "age_of_domain", "DNSRecord", "web_traffic",
    "Page_Rank", "Google_Index", "Links_pointing_to_page",
    "Statistical_report"
]

def generate_record():
    record = {}

    for feature in features:
        if feature == "Redirect":
            record[feature] = random.choice([-1, 0, 1])
        else:
            record[feature] = random.choice([-1, 1])

    # Result label
    record["Result"] = random.choice([-1, 1])

    return record

# 🔹 Generate Multiple Records
data = [generate_record() for _ in range(500)]

# 🔹 Insert into MongoDB
collection.insert_many(data)

print("Data inserted successfully!")
