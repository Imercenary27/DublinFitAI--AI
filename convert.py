import glob
import os
import pandas as pd
import json

def batch_json_to_csv(input_dir, output_csv):
    # Desired column order
    columns = [
        'monitor_id', 'datetime', 'laeq', 'lafmax', 'la10', 'la90',
        'lceq', 'lcfmax', 'lc10', 'lc90'
    ]
    all_data = []
    
    for json_file in glob.glob(os.path.join(input_dir, '*.json')):
        with open(json_file, 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON: {json_file}")
                continue

            # Normalize JSON (handles both list of dicts and single dict)
            df = pd.json_normalize(data)
            
            # Extract monitor_id from filename (without extension)
            monitor_id = os.path.splitext(os.path.basename(json_file))[0]
            df.insert(0, 'monitor_id', monitor_id)
            
            # Ensure all required columns exist
            for col in columns:
                if col not in df.columns:
                    df[col] = ""
            
            # Reorder columns
            df = df[columns]
            
            all_data.append(df)
    
    if all_data:
        pd.concat(all_data, ignore_index=True).to_csv(output_csv, index=False)
        print("Batch JSON to CSV conversion completed successfully.")
    else:
        print("No JSON files found or no data to process.")

# Example usage
batch_json_to_csv('./json', 'combined_output.csv')
