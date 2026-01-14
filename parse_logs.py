import pandas as pd
import json
import hashlib
from datetime import datetime

print("Starting log parsing...")
print("=" * 60)

# File paths
input_file = 'data/combined_cowrie_logs.json'
output_file = 'data/processed_logs.csv'

# Storage for parsed data
parsed_data = []
total_lines = 0
failed_logins = 0

# Parse the file
print("Reading and processing logs (this may take 2-5 minutes)...")

try:
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            total_lines += 1
            
            # Progress indicator every 10,000 lines
            if total_lines % 10000 == 0:
                print(f"  Processed {total_lines:,} lines... ({failed_logins:,} failed logins found)")
            
            try:
                entry = json.loads(line.strip())
                
                # Only extract failed login attempts (brute-force focus)
                if entry.get('eventid') == 'cowrie.login.failed':
                    failed_logins += 1
                    
                    # Hash IP for privacy (GDPR compliance)
                    src_ip = entry.get('src_ip', 'unknown')
                    hashed_ip = hashlib.sha256(src_ip.encode()).hexdigest()[:16]  # First 16 chars
                    
                    parsed_data.append({
                        'timestamp': entry.get('timestamp'),
                        'src_ip_hash': hashed_ip,
                        'src_ip_original': src_ip,  # Keep for geolocation (will hash later)
                        'username': entry.get('username', 'N/A'),
                        'password': entry.get('password', 'N/A'),
                        'session': entry.get('session', 'N/A')
                    })
                    
            except json.JSONDecodeError:
                continue  # Skip malformed lines
            except Exception as e:
                continue  # Skip any other errors
    
    print(f"\n✅ Parsing complete!")
    print(f"   Total lines read: {total_lines:,}")
    print(f"   Failed login attempts: {failed_logins:,}")
    
    # Convert to DataFrame
    print("\nConverting to DataFrame...")
    df = pd.DataFrame(parsed_data)
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    
    # Extract time features for clustering
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['date'] = df['timestamp'].dt.date
    
    # Remove rows with invalid timestamps
    df = df.dropna(subset=['timestamp'])
    
    # Save to CSV
    print(f"Saving to {output_file}...")
    df.to_csv(output_file, index=False)
    
    print("\n" + "=" * 60)
    print("✅ SUCCESS!")
    print(f"📊 Processed data saved to: {output_file}")
    print(f"📈 Total failed login attempts: {len(df):,}")
    print(f"📅 Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"🌍 Unique source IPs: {df['src_ip_hash'].nunique():,}")
    print(f"👤 Unique usernames tried: {df['username'].nunique():,}")
    print(f"🔑 Unique passwords tried: {df['password'].nunique():,}")
    print("=" * 60)
    
except FileNotFoundError:
    print("❌ ERROR: combined_cowrie_logs.json not found in data folder!")
except Exception as e:
    print(f"❌ ERROR: {e}")