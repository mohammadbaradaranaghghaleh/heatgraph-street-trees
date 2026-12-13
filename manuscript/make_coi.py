"""Word file with the competing-interest declaration (Urban Climate asks for .doc/.docx)."""
import zipfile
from pathlib import Path

PARAS = ["Declaration of competing interests",
         "Manuscript: When should street trees follow pedestrians? A closed-form screening rule for heat-exposure "
         "planting, tested in 30 neighbourhoods",
         "Authors: Mohammad Baradaran Aghghaleh, Khorshid Mehrabi, Ali Yazdani",
         "The authors declare that they have no known competing financial interests or personal relationships that "
         "could have appeared to influence the work reported in this paper."]
NS = "http://schemas.openxmlformats.org/"
FILES = {
    "[Content_Types].xml": f'<Types xmlns="{NS}package/2006/content-types"><Default Extension="rels" ContentType='
    '"application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.'
    'wordprocessingml.document.main+xml"/></Types>',
    "_rels/.rels": f'<Relationships xmlns="{NS}package/2006/relationships"><Relationship Id="rId1" Type="{NS}'
    'officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
    "word/document.xml": f'<w:document xmlns:w="{NS}wordprocessingml/2006/main"><w:body>'
    + "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in PARAS) + "</w:body></w:document>",
}
with zipfile.ZipFile(Path(__file__).with_name("upload_urban_climate") / "declaration_of_interest.docx", "w") as z:
    for name, body in FILES.items():
        z.writestr(name, '<?xml version="1.0" encoding="UTF-8"?>' + body)
print("declaration_of_interest.docx written")
