"""
PDF text extraction utility module for extracting text from PDF resumes
"""

import fitz  # PyMuPDF
import os


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text from a PDF file using PyMuPDF

    Args:
        pdf_path (str): Path to the PDF file

    Returns:
        str: Extracted text from the PDF
    """

    try:
        # Check if file exists
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        # Open the PDF document
        doc = fitz.open(pdf_path)

        # Extract text from all pages
        text = ""
        for page_num in range(doc.page_count):
            page = doc[page_num]
            text += page.get_text()

            # Add page break for better readability
            if page_num < doc.page_count - 1:
                text += "\n\n--- Page Break ---\n\n"

        # Close the document
        doc.close()

        # Clean up the text
        text = text.strip()

        # Remove excessive whitespace
        lines = text.split("\n")
        cleaned_lines = []
        for line in lines:
            cleaned_line = line.strip()
            if cleaned_line:  # Only add non-empty lines
                cleaned_lines.append(cleaned_line)

        # Join lines with single newlines
        cleaned_text = "\n".join(cleaned_lines)

        return cleaned_text

    except Exception as e:
        print(f"Error extracting text from PDF {pdf_path}: {e}")
        return f"Error: Could not extract text from PDF. {str(e)}"
