import json
from collections import OrderedDict
import sys

def merge_duplicates(pairs):
    d = OrderedDict()
    for k, v in pairs:
        if k in d:
            if isinstance(v, list) and isinstance(d[k], list):
                d[k].extend(v)
            else:
                # Should not happen given the file structure, but safe fallback
                pass
        else:
            d[k] = v
    return d

def main():
    path = r'e:\PythonProject1\data\labels\labels_multiscore.json'
    print(f"Reading and fixing {path}...")
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f, object_pairs_hook=merge_duplicates)
        
        # Check if 140/141 exist and 14 is missing, just in case (optional heuristic)
        # But strictly following user instruction: merge duplicate keys.
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            
        print("Successfully merged duplicate keys.")
        
        # Print keys to verify
        print("Current keys:", list(data.keys()))
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()