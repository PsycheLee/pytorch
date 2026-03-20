import pandas as pd

INPUT_EXCEL = r'D:\codeRepo\pytorch\zjop\tests_final.xlsx'
OUTPUT_EXCEL = r'D:\codeRepo\pytorch\zjop\tests_summary.xlsx'

def generate_summary():
    xls = pd.ExcelFile(INPUT_EXCEL)
    sheet_data = {}
    
    for sheet_name in xls.sheet_names:
        print(f"Processing sheet: {sheet_name}")
        df = pd.read_excel(xls, sheet_name=sheet_name)
        
        # Filter columns
        cols_to_keep = []
        for col in df.columns:
            col_str = str(col)
            # Exclude parameter-related columns
            if col_str.startswith('input_') or col_str.startswith('arg_') or col_str == 'activation':
                continue
            cols_to_keep.append(col)
            
        filtered_df = df[cols_to_keep]
        sheet_data[sheet_name] = filtered_df
        
    print(f"Writing to {OUTPUT_EXCEL}...")
    with pd.ExcelWriter(OUTPUT_EXCEL, engine='openpyxl') as writer:
        for sheet_name, df in sheet_data.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            
    print("Summary generation complete!")

if __name__ == '__main__':
    generate_summary()