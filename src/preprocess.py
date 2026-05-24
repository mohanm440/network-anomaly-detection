import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os
import pickle

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def load_data(data_dir='data/'):
    """Load all CSV files from the data folder and combine them."""
    all_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

    if not all_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    # FIX: Check for UNSW-NB15 pre-processed splits to avoid row collapse
    unsw_splits = [f for f in all_files if "UNSW_NB15_training-set" in f or "UNSW_NB15_testing-set" in f]
    if unsw_splits:
        print("Detected UNSW-NB15 pre-processed splits. Ignoring raw CSVs to prevent schema misalignment.")
        all_files = unsw_splits

    print(f"Found {len(all_files)} CSV file(s): {all_files}")

    dfs = []
    for file in all_files:
        path = os.path.join(data_dir, file)
        try:
            df = pd.read_csv(path, encoding='utf-8', low_memory=False)
            print(f"  Loaded {file}: {df.shape[0]} rows, {df.shape[1]} columns")
            dfs.append(df)
        except Exception as e:
            print(f"  Skipping {file}: {e}")

    combined = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal dataset size: {combined.shape}")
    return combined


# ─────────────────────────────────────────────
# 2. CLEAN DATA
# ─────────────────────────────────────────────
def clean_data(df):
    """Remove invalid, missing, and duplicate rows."""
    print("\n--- Cleaning Data ---")
    print(f"Before cleaning: {df.shape}")

    df.columns = df.columns.str.strip()
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    print(f"After cleaning:  {df.shape}")
    return df


# ─────────────────────────────────────────────
# 3. ENCODE LABELS
# ─────────────────────────────────────────────
def encode_labels(df, label_col=None):
    print("\n--- Encoding Labels ---")

    possible_labels = ['label', 'Label', 'Label ', 'class',
                       'attack_cat', 'Class', 'category']
    label_col = next((c for c in possible_labels if c in df.columns), None)

    if label_col is None:
        raise ValueError(f"No label column found! Available columns: {list(df.columns)}")

    print(f"Using label column: '{label_col}'")
    print("\nLabel distribution:")
    print(df[label_col].value_counts())

    col = df[label_col]
    if col.dtype in ['int64', 'float64']:
        df['binary_label'] = col.astype(int)
    else:
        df['binary_label'] = col.apply(
            lambda x: 0 if str(x).strip().upper() == 'BENIGN' else 1
        )

    le = LabelEncoder()
    df['multi_label'] = le.fit_transform(df[label_col].astype(str).str.strip())

    os.makedirs('models', exist_ok=True)
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)

    print(f"\nNormal samples : {(df['binary_label'] == 0).sum()}")
    print(f"Attack samples : {(df['binary_label'] == 1).sum()}")

    return df, le


# ─────────────────────────────────────────────
# 4. SELECT FEATURES
# ─────────────────────────────────────────────
def select_features(df):
    print("\n--- Selecting Features ---")

    drop_cols = ['label', 'Label', 'Label ', 'binary_label', 'multi_label',
                 'class', 'attack_cat', 'Class', 'category',
                 'srcip', 'dstip', 'sport', 'dsport',
                 'proto', 'state', 'service',
                 'Flow ID', 'Source IP', 'Destination IP',
                 'Source Port', 'Destination Port', 'Timestamp']

    feature_df = df.drop(columns=drop_cols, errors='ignore')
    feature_df = feature_df.select_dtypes(include=[np.number])

    # FIX: Save feature columns so the dashboard can align live capture payloads to these features
    os.makedirs('models', exist_ok=True)
    with open('models/feature_columns.pkl', 'wb') as f:
        pickle.dump(list(feature_df.columns), f)

    print(f"Number of features selected: {feature_df.shape[1]}")
    print(f"Features: {list(feature_df.columns[:10])} ...")

    return feature_df


# ─────────────────────────────────────────────
# 5. SCALE FEATURES
# ─────────────────────────────────────────────
def scale_features(X_train, X_test):
    print("\n--- Scaling Features ---")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    print("Features scaled using StandardScaler.")
    print("Scaler saved to models/scaler.pkl")

    return X_train_scaled, X_test_scaled, scaler


# ─────────────────────────────────────────────
# 6. MAIN PIPELINE
# ─────────────────────────────────────────────
def preprocess(data_dir='data/'):
    df = load_data(data_dir)
    df = clean_data(df)
    df, label_encoder = encode_labels(df)

    X = select_features(df)
    y_binary = df['binary_label'].values
    y_multi  = df['multi_label'].values

    print(f"\nFinal feature count: {X.shape[1]}")
    print(f"Total samples: {X.shape[0]}")

    X_train, X_test, y_train_b, y_test_b, y_train_m, y_test_m = train_test_split(
        X, y_binary, y_multi,
        test_size=0.2,
        random_state=42,
        stratify=y_binary
    )

    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    os.makedirs('data/processed', exist_ok=True)
    np.save('data/processed/X_train.npy',        X_train_scaled)
    np.save('data/processed/X_test.npy',         X_test_scaled)
    np.save('data/processed/y_train_binary.npy', y_train_b)
    np.save('data/processed/y_test_binary.npy',  y_test_b)
    np.save('data/processed/y_train_multi.npy',  y_train_m)
    np.save('data/processed/y_test_multi.npy',   y_test_m)

    print("\n✓ Preprocessing complete!")
    print(f"  Train samples: {X_train_scaled.shape[0]}")
    print(f"  Test  samples: {X_test_scaled.shape[0]}")
    print(f"  Features:      {X_train_scaled.shape[1]}")
    print("  Saved to data/processed/")

    return X_train_scaled, X_test_scaled, y_train_b, y_test_b, y_train_m, y_test_m, scaler, label_encoder


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    preprocess(data_dir='data/')