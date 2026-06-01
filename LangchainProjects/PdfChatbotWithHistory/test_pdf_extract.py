import fitz  # PyMuPDF

pdf_path = "pdf2.pdf"  # put your PDF in same folder

doc = fitz.open(pdf_path)

for i, page in enumerate(doc):
    text = page.get_text("text")
    print("PAGE", i + 1, "TEXT LENGTH:", len(text))
    print(text[:500])
    print("-" * 50)