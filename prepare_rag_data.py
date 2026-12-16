import os
import json
import csv
import pandas as pd

BASE_DIR = r"d:\probleam"
OUTPUT_RAG_DIR = os.path.join(BASE_DIR, "rag_database")

def process_automobile():
    file_path = os.path.join(BASE_DIR, "automobile", "automobile", "imports-85.data")
    if not os.path.exists(file_path):
        return []
    
    headers = [
        "symboling", "normalized_losses", "make", "fuel_type", "aspiration",
        "num_of_doors", "body_style", "drive_wheels", "engine_location",
        "wheel_base", "length", "width", "height", "curb_weight",
        "engine_type", "num_of_cylinders", "engine_size", "fuel_system",
        "bore", "stroke", "compression_ratio", "horsepower", "peak_rpm",
        "city_mpg", "highway_mpg", "price"
    ]
    
    records = []
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for idx, row in enumerate(reader):
            if not row or len(row) < 26:
                continue
            item = dict(zip(headers, row))
            doc_text = (
                f"Automobile Model Spec: Make={item['make']}, Body={item['body_style']}, "
                f"Fuel={item['fuel_type']}, Engine Size={item['engine_size']}cc, "
                f"Horsepower={item['horsepower']}hp, Price=${item['price']}, "
                f"City MPG={item['city_mpg']}, Highway MPG={item['highway_mpg']}, "
                f"Risk Symboling={item['symboling']}."
            )
            records.append({
                "id": f"automobile_{idx}",
                "source": "UCI Automobile Imports 1985",
                "text": doc_text,
                "metadata": item
            })
    print(f"[RAG Ingestion] Processed {len(records)} records from UCI Automobile dataset.")
    return records

def process_newtransport():
    file_path = os.path.join(BASE_DIR, "newtransport", "Synthetic_Transportation_Dataset_Expanded_v2.csv")
    if not os.path.exists(file_path):
        return []
    
    df = pd.read_csv(file_path)
    records = []
    # Sample up to 500 records for vector RAG summary index
    sample_df = df.head(500)
    for idx, row in sample_df.iterrows():
        doc_text = (
            f"Transportation Record #{row['Record_ID']}: Road ID={row['Road_ID']}, "
            f"Vehicle Type={row['Vehicle_Type']}, Vehicle Count={row['Vehicle_Count']}, "
            f"Avg Speed={row['Avg_Speed(km/h)']} km/h, Traffic Density={row['Traffic_Density']}, "
            f"Weather={row['Weather']}, Visibility={row['Visibility(m)']}m, "
            f"Road Condition={row['Road_Condition']}, Accident={row['Accident_Occurred']}, "
            f"Severity={row['Accident_Severity']}."
        )
        records.append({
            "id": f"newtransport_{row['Record_ID']}",
            "source": "Synthetic Transportation Dataset",
            "text": doc_text,
            "metadata": row.to_dict()
        })
    print(f"[RAG Ingestion] Processed {len(records)} records from Synthetic Transportation dataset.")
    return records

def process_comprehensive_transport():
    bike_path = os.path.join(BASE_DIR, "comprehancive-transport-dataset", "structured_bike_data_cleaned.json")
    car_path = os.path.join(BASE_DIR, "comprehancive-transport-dataset", "structured_car_data_cleaned.json")
    
    records = []
    for path, vehicle_kind in [(car_path, "Car"), (bike_path, "Bike")]:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for idx, item in enumerate(data):
                    doc_text = (
                        f"{vehicle_kind} Spec: Name={item.get('name')}, Price={item.get('price')}, "
                        f"Fuel={item.get('fuel')}, Mileage={item.get('mileage')}, "
                        f"Engine={item.get('cc')}, Power={item.get('power')}, "
                        f"Transmission={item.get('transmission')}, Safety={item.get('safety')}."
                    )
                    records.append({
                        "id": f"comprehensive_{vehicle_kind.lower()}_{idx}",
                        "source": f"Comprehensive Transport ({vehicle_kind})",
                        "text": doc_text,
                        "metadata": item
                    })
    print(f"[RAG Ingestion] Processed {len(records)} records from Comprehensive Transport dataset.")
    return records

def process_indian_car():
    file_path = os.path.join(BASE_DIR, "indian-car-dataset", "shrey_car_dataset.csv")
    if not os.path.exists(file_path):
        return []
    
    df = pd.read_csv(file_path)
    records = []
    for idx, row in df.iterrows():
        doc_text = (
            f"Indian Car Spec: Make={row.get('Make')}, Model={row.get('Model')}, Variant={row.get('Variant')}, "
            f"Ex-Showroom Price={row.get('Ex-Showroom_Price')}, Fuel Type={row.get('Fuel_Type')}, "
            f"Displacement={row.get('Displacement')} cc, Body Type={row.get('Body_Type')}, "
            f"Transmission={row.get('Type')}, Power={row.get('Power.1')} PS, Torque={row.get('Torque.1')} Nm."
        )
        records.append({
            "id": f"indian_car_{idx}",
            "source": "Indian Car Dataset",
            "text": doc_text,
            "metadata": row.fillna("").to_dict()
        })
    print(f"[RAG Ingestion] Processed {len(records)} records from Indian Car dataset.")
    return records

def main():
    os.makedirs(OUTPUT_RAG_DIR, exist_ok=True)
    all_documents = []
    
    all_documents.extend(process_automobile())
    all_documents.extend(process_newtransport())
    all_documents.extend(process_comprehensive_transport())
    all_documents.extend(process_indian_car())
    
    output_file = os.path.join(OUTPUT_RAG_DIR, "unified_rag_documents.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_documents, f, indent=2)
        
    print(f"\n[RAG Engine Ready] Ingested total {len(all_documents)} documents into {output_file}")

if __name__ == "__main__":
    main()
