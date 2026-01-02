from markitdown import MarkItDown

md = MarkItDown(enable_plugins=False)
md_data = md.convert("./s1_agent/data/data.xlsx")
data = md_data.text_content

def get_s1_maintenance_record(question: str) -> str:
    "Return data from S1 maintenance records"
    
    return data