from markdown_pdf import Section, MarkdownPdf

pdf = MarkdownPdf(toc_level=2)
pdf.add_section(Section(open("Project_Explanation.md", encoding="utf-8").read()))
pdf.save("Project_Explanation.pdf")
print("PDF successfully generated!")
