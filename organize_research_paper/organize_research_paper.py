#!/usr/bin/env python3
import pypdfium2 as pdfium
import os
import re
import shutil
import sys

# Standard Journal Mappings
DEFAULT_JOURNAL_MAP = {
    r"Physical\s+Review\s+B|PhysRevB|\bPRB\b": "PRB",
    r"Physical\s+Review\s+Letters|PhysRevLett|\bPRL\b": "PRL",
    r"Physical\s+Review\s+X|PhysRevX|\bPRX\b": "PRX",
    r"Physical\s+Review\s+Materials|PhysRevMaterials|\bPRM\b": "PRM",
    r"Physical\s+Review\s+A|PhysRevA|\bPRA\b": "PRA",
    r"Nature\s+Communications|Nature\s+Commun|Nat_Commun": "Nat_Commun",
    r"Scientific\s+Reports|Sci\s+Rep|Sci_Rep": "Sci_Rep",
    r"Nature\s+Materials|Nat_Mater": "Nat_Mater",
    r"Nature\s+Physics|Nat_Phys": "Nat_Phys",
    r"Nature\s+Nanotechnology|Nat_Nanotech": "Nat_Nanotech",
    r"Nature": "Nature",
    r"Science": "Science",
    r"Journal\s+of\s+Physics:\s+Condensed\s+Matter|J\.\s+Phys\.\s+Condens\.\s+Matter|\bJPCM\b": "JPCM",
    r"Applied\s+Physics\s+Letters|Appl\.\s+Phys\.\s+Lett\.|\bAPL\b": "APL",
    r"Proceedings\s+of\s+the\s+National\s+Academy\s+of\s+Sciences|PNAS": "PNAS",
    r"National\s+Science\s+Review|NSR": "NSR",
    r"Science\s+China|Sci_China": "Sci_China",
    r"Nano\s+Letters|Nano_Lett": "Nano_Lett",
    r"ACS\s+Nano|ACS_Nano": "ACS_Nano",
    r"arXiv": "arXiv",
}

def sanitize(text):
    """Replaces spaces and illegal characters with underscores."""
    s = re.sub(r'[\s\.\,\:\;\-\*\?\"\'\<\>\|\\\/]+', '_', text)
    s = s.strip('_')
    return s[:150] # Truncate to avoid OS path length limits

def get_short_journal(text, filename, journal_map):
    combined = text[:2000] + " " + filename
    for pattern, short in journal_map.items():
        if re.search(pattern, combined, re.IGNORECASE):
            return short
    return "Journal"

def extract_metadata(pdf_path, journal_map):
    try:
        pdf = pdfium.PdfDocument(pdf_path)
        text = ""
        # Read first 2 pages for metadata
        for i in range(min(2, len(pdf))):
            page = pdf.get_page(i)
            textpage = page.get_textpage()
            text += textpage.get_text_range()
        pdf.close()
        
        # Year extraction (19xx or 20xx)
        years = re.findall(r"\b(19\d{2}|20\d{2})\b", text[:3000])
        year = years[0] if years else "UnknownYear"
        
        # Category heuristics
        exp_keywords = ["measurement", "growth", "synthesis", "experiment", "measured", "XRD", "transport", "ARPES", "STM"]
        theo_keywords = ["DFT", "calculation", "theoretical", "band structure", "electronic structure", "VASP", "Wannier", "simulation"]
        review_keywords = ["review", "Review Article", "Overview"]
        thesis_keywords = ["thesis", "dissertation", "degree", "Philosophy", "University"]
        
        lower_text = text.lower()
        lower_fn = os.path.basename(pdf_path).lower()
        
        if any(k in lower_text or k in lower_fn for k in thesis_keywords): cat = "Thesis"
        elif any(k in lower_text for k in review_keywords): cat = "Review"
        elif any(k in lower_text for k in exp_keywords) and any(k in lower_text for k in theo_keywords): cat = "Both"
        elif any(k in lower_text for k in theo_keywords): cat = "Theoretical"
        else: cat = "Experimental"
        
        journal = get_short_journal(text, lower_fn, journal_map)
        
        # Title heuristic: first significant line
        lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 25]
        title = lines[0] if lines else "Title"
        
        return year, journal, title, cat
    except Exception as e:
        return None

import hashlib

def calculate_md5(file_path):
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def remove_duplicates(target_dir):
    print("\nScanning for duplicate files...")
    hashes = {}
    duplicates = []
    for root, dirs, files in os.walk(target_dir):
        for f in files:
            if f.lower().endswith(".pdf"):
                path = os.path.join(root, f)
                file_hash = calculate_md5(path)
                if file_hash in hashes:
                    duplicates.append(path)
                else:
                    hashes[file_hash] = path
    
    if duplicates:
        print(f"Found {len(duplicates)} duplicate papers. Removing...")
        for dup in duplicates:
            try:
                os.remove(dup)
                print(f"  Deleted: {os.path.basename(dup)}")
            except Exception as e:
                print(f"  Error deleting {dup}: {e}")
    else:
        print("No duplicates found.")

def main():
    print("=== Interactive Research Paper Organizer ===")
    
    src_dir = input("Enter the SOURCE folder path to scan for PDFs: ").strip()
    if not os.path.isdir(src_dir):
        print("Error: Source directory does not exist.")
        return

    dest_dir = input("Enter the DESTINATION folder path (e.g., Research_Library): ").strip()
    
    action = input("Should I MOVE or COPY the files? (move/copy) [copy]: ").lower().strip() or "copy"
    if action not in ["move", "copy"]:
        print("Invalid action. Defaulting to copy.")
        action = "copy"

    print("\nStarting scan...")
    
    # Standard exclusions
    exclude_patterns = [
        r"latest_Writeups/", r"\bDraft\b", r"cover_letter", r"Cover_letter", 
        r"Comment", r"Response_to", r"Response_\d", r"\bfinal\b", r"\brevised\b", 
        r"Submitted", r"Queries", r"SDS", r"Datasheet", r"Manual"
    ]

    files_to_process = []
    for root, dirs, files in os.walk(src_dir):
        if dest_dir and os.path.abspath(dest_dir) in os.path.abspath(root): continue
        for f in files:
            if f.lower().endswith(".pdf"):
                path = os.path.join(root, f)
                if any(re.search(pat, path) for pat in exclude_patterns):
                    continue
                files_to_process.append(path)

    total = len(files_to_process)
    print(f"Found {total} valid PDFs to process.\n")

    for i, path in enumerate(files_to_process):
        print(f"[{i+1}/{total}] Processing: {os.path.basename(path)}")
        meta = extract_metadata(path, DEFAULT_JOURNAL_MAP)
        
        if meta:
            year, journal, title, cat = meta
            new_name = f"{year}_{journal}_{sanitize(title)}.pdf"
            
            target_folder = os.path.join(dest_dir, cat)
            os.makedirs(target_folder, exist_ok=True)
            
            dest_path = os.path.join(target_folder, new_name)
            
            # Simple conflict avoidance
            if os.path.exists(dest_path) and os.path.abspath(path) != os.path.abspath(dest_path):
                dest_path = dest_path.replace(".pdf", "_alt.pdf")

            try:
                if action == "move":
                    shutil.move(path, dest_path)
                else:
                    shutil.copy2(path, dest_path)
            except Exception as e:
                print(f"  Error: {e}")
        else:
            print(f"  Skipped: Could not read metadata.")

    remove_duplicates(dest_dir)
    print(f"\nDone! Files have been {action}d to '{dest_dir}'.")

if __name__ == "__main__":
    main()
