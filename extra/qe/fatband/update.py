#!/usr/bin/env python3

import os
import re
import glob
import shutil

class QEInputParser:
    def __init__(self, filename=None):
        self.filename = filename
        # Stores { '&CONTROL': {'prefix': "'si'", ...}, ... }
        self.namelists = {} 
        # Stores { 'ATOMIC_POSITIONS': ['Si 0.0 0.0 0.0', ...], ... }
        self.cards = {}      
        self.namelist_order = [] 
        self.card_order = []     
        
        if filename and os.path.exists(filename):
            self.parse()

    def parse(self):
        with open(self.filename, 'r') as f:
            lines = f.readlines()
        
        current_namelist = None
        namelist_start = re.compile(r'^\s*&(\w+)', re.IGNORECASE)
        namelist_end = re.compile(r'^\s*/')
        
        known_cards = {
            'ATOMIC_SPECIES', 'ATOMIC_POSITIONS', 'K_POINTS', 'CELL_PARAMETERS',
            'OCCUPATIONS', 'CONSTRAINTS', 'ATOMIC_FORCES', 'CLIMBING_IMAGES'
        }

        i = 0
        while i < len(lines):
            line = lines[i].strip()
            # Skip comments/empty
            if not line or line.startswith('!') or line.startswith('#'):
                i += 1
                continue

            # 1. Start Namelist
            nl_match = namelist_start.match(line)
            if nl_match:
                name = nl_match.group(1).upper()
                current_namelist = name
                if name not in self.namelists:
                    self.namelists[name] = {}
                    self.namelist_order.append(name)
                i += 1
                continue

            # 2. End Namelist
            if current_namelist and namelist_end.match(line):
                current_namelist = None
                i += 1
                continue

            # 3. Inside Namelist
            if current_namelist:
                line_content = line.split('!')[0].split('#')[0] # remove comments
                parts = line_content.split(',')
                for part in parts:
                    if '=' in part:
                        k, v = part.split('=', 1)
                        self.namelists[current_namelist][k.strip().lower()] = v.strip()
                i += 1
                continue

            # 4. Cards
            first_word = line.split()[0].upper()
            if first_word in known_cards or any(k in line.upper() for k in known_cards):
                card_name = first_word
                # Handle args like {angstrom}
                for kc in known_cards:
                    if line.upper().startswith(kc):
                        card_name = kc
                        break
                
                self.card_order.append(card_name)
                self.cards[card_name] = {'header': line, 'data': []}
                
                i += 1
                while i < len(lines):
                    sub_line = lines[i].strip()
                    # Check if next block starts
                    is_new_nl = namelist_start.match(sub_line)
                    is_new_card = False
                    if sub_line:
                        for kc in known_cards:
                            if sub_line.upper().startswith(kc):
                                is_new_card = True; break
                    
                    if is_new_nl or is_new_card: break
                    
                    if sub_line: # Store non-empty lines
                        self.cards[card_name]['data'].append(lines[i].rstrip())
                    i += 1
                continue
            i += 1

    def sync_structure_from(self, source_parser):
        """
        1. Adopt Namelist structure (order) from Source.
        2. Force copy 'outdir', 'pseudo_dir' from Source.
        3. Keep other values from Self (Target) if they exist.
        4. Copy Geometry (Cards) from Source (optional, usually safer for scf->bands).
        """
        print(f"\n>> Syncing format and directories from {source_parser.filename} to {self.filename}...")

        # Keys that MUST be copied from Source
        force_copy_keys = ['outdir', 'pseudo_dir', 'wfcdir', 'prefix']

        new_namelists = {}
        new_namelist_order = []

        # --- PROCESS NAMELISTS ---
        # Iterate over SOURCE namelists to maintain SOURCE format/order
        for nl_name in source_parser.namelist_order:
            new_namelist_order.append(nl_name)
            new_namelists[nl_name] = {}
            
            src_data = source_parser.namelists.get(nl_name, {})
            tgt_data = self.namelists.get(nl_name, {})
            
            # Iterate over SOURCE keys to maintain SOURCE order
            for key, src_val in src_data.items():
                # RULE 1: If it's a directory/path, FORCE COPY from Source
                if key in force_copy_keys:
                    new_namelists[nl_name][key] = src_val
                    print(f"   [->] Forced Copy: {key} = {src_val}")
                
                # RULE 2: If Target has the value, KEEP Target value (preserve physics)
                elif key in tgt_data:
                    new_namelists[nl_name][key] = tgt_data[key]
                    # print(f"   [ok] Kept Original: {key} = {tgt_data[key]}")
                
                # RULE 3: If Target misses it, copy from Source (fill gaps)
                else:
                    new_namelists[nl_name][key] = src_val
            
            # RULE 4: If Target has extra keys not in Source (e.g., nbnd in bands.in), ADD them
            for key, tgt_val in tgt_data.items():
                if key not in new_namelists[nl_name]:
                    new_namelists[nl_name][key] = tgt_val
                    print(f"   [+] Preserved Unique Param: {key} = {tgt_val}")

        # Update self with the new structured data
        self.namelists = new_namelists
        self.namelist_order = new_namelist_order

        # --- PROCESS CARDS ---
        # Usually, if you update directories, you also want geometry (Cell, Positions) 
        # to match exactly to avoid crashes.
        # However, if 'K_POINTS' is different (e.g. bands path), keep Target.
        
        for card in source_parser.card_order:
            # If it's K_POINTS, we generally trust the Target (bands path vs scf grid)
            if 'K_POINTS' in card:
                if card in self.cards:
                    print(f"   [ok] Preserving Target K_POINTS")
                    continue
            
            # For Cell/Positions, usually better to Sync with Source to match outdir
            # But prompt said "keep original values". 
            # If you want to force geometry sync, uncomment the next lines.
            
            # Default: Keep Target cards if they exist, otherwise add Source cards
            if card not in self.cards:
                self.cards[card] = source_parser.cards[card]
                if card not in self.card_order:
                    self.card_order.append(card)

    def write(self, output_filename):
        with open(output_filename, 'w') as f:
            # Write Namelists
            for nl in self.namelist_order:
                f.write(f"&{nl}\n")
                # Write in order
                for k, v in self.namelists[nl].items():
                    f.write(f"   {k:20} = {v}\n")
                f.write("/\n\n")
            
            # Write Cards
            for card in self.card_order:
                if card in self.cards:
                    data_block = self.cards[card]
                    f.write(f"{data_block['header']}\n")
                    for line in data_block['data']:
                        f.write(f"{line}\n")
                    f.write("\n")
        
        print(f">> Successfully updated: {output_filename}")

def get_files():
    return sorted(glob.glob("*.in"))

def interactive_menu():
    print("=========================================")
    print("    QE FORMAT SYNC & DIRECTORY REPAIR    ")
    print("=========================================")
    
    files = get_files()
    if not files:
        print("No .in files found.")
        return

    print("\nAvailable Input Files:")
    for idx, f in enumerate(files):
        print(f"[{idx+1}] {f}")

    # Step 1: Source
    print("\nStep 1: Select SOURCE (Template with correct outdir/tmpdir)")
    try:
        src_idx = int(input("Enter number: ")) - 1
        source_file = files[src_idx]
    except:
        print("Invalid selection."); return

    # Step 2: Targets
    print(f"\nStep 2: Select TARGETS (Files to fix, keeping their physics)")
    print("Enter numbers separated by space (e.g. '2 3') or 'all'")
    target_input = input("Selection: ")
    
    target_files = []
    if target_input.lower() == 'all':
        target_files = [f for f in files if f != source_file]
    else:
        try:
            idxs = [int(x) - 1 for x in target_input.split()]
            for i in idxs:
                if 0 <= i < len(files): target_files.append(files[i])
        except: return

    # Process
    source_parser = QEInputParser(source_file)
    
    for t_file in target_files:
        if t_file == source_file: continue
        
        # Backup
        shutil.copy(t_file, t_file + ".bak")
        
        # Parse Target
        target_parser = QEInputParser(t_file)
        
        # Sync
        target_parser.sync_structure_from(source_parser)
        
        # Write
        target_parser.write(t_file)

    print("\nDone! Original files saved as .bak")

if __name__ == "__main__":
    interactive_menu()
