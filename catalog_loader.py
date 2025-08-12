import csv, pathlib
from collections import defaultdict

def load_catalog(csv_path="data/construction_materials_india.csv"):
    path = pathlib.Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Catalog CSV not found: {csv_path}")

    materials = defaultdict(list)  # {canonical: [aliases...] }
    units = defaultdict(set)       # {unit: {aliases...}}  (you can merge into your UNITS)

    default_units = {}             # {canonical: "kg"/"bag"/...}
    categories = {}                # {canonical: "binders"/...}
    brands = defaultdict(list)     # {canonical: [brands...]}

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            canon = row["material"].strip().lower()
            categories[canon] = row.get("category","").strip().lower()
            default_units[canon] = row.get("default_unit","").strip().lower()

            # gather aliases from all language columns
            alias_cols = [k for k in row.keys() if k.startswith("aliases_")]
            alias_list = []
            for c in alias_cols:
                if row.get(c):
                    alias_list += [a.strip().lower() for a in row[c].split("|") if a.strip()]
            # include canonical too
            alias_list.append(canon)
            materials[canon] += sorted(set(alias_list))

            # brands
            if row.get("brands"):
                brands[canon] += [b.strip().lower() for b in row["brands"].split("|") if b.strip()]

            # unit aliases
            if row.get("unit_aliases"):
                for u in row["unit_aliases"].split("|"):
                    u = u.strip().lower()
                    if not u: continue
                    units[row["default_unit"].strip().lower()].add(u)

    # turn unit alias sets to lists and ensure base key included
    units = {base: sorted(set(list(als) + [base])) for base, als in units.items()}
    return {
        "materials": dict(materials),
        "units": units,
        "default_units": default_units,
        "categories": categories,
        "brands": dict(brands),
    }
