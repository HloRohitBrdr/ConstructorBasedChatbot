# materials_config.py
# Materials + unit aliases (Hindi/Hinglish/Urdu; extend with site slang/brands)

MATERIALS = {
    # Cement & Plaster
    "cement": ["cement","सीमेंट","سیمنٹ","siment","ultratech","ambuja","jk cement","acc cement"],
    "white cement": ["white cement","सफेद सीमेंट","safed cement","birla white"],
    "wall putty": ["putty","पुट्टी","پوٹی","پُٹی","wall putty","wal putty","birla putty","walputti","putti"],

    # Sand & Aggregates
    "sand": ["sand","रेत","reta","ret","balu","बालू","ریत","ریتا","reti","river sand","m-sand","msand"],
    "aggregate": ["aggregate","gravel","बजरी","bajri","gitty","गिट्टी","گٹی","بجری","crushed stone","20mm","40mm"],
    "stone dust": ["stone dust","पत्थर की धूल","crusher dust","stonedust","dust"],

    # Steel
    "tmt bar": ["tmt","tmt bar","steel rod","saria","सरिया","rebar","iron rod"],
    "binding wire": ["binding wire","बाइंडिंग वायर","iron wire","वायर","تار","wire","cable","केबल"],

    # Bricks & Blocks
    "bricks": ["brick","bricks","ईंट","eent","int","it","red brick","red bricks"],
    "aac block": ["aac block","aac blocks","एएसी ब्लॉक","siporex","lightweight blocks"],
    "fly ash brick": ["fly ash brick","fly ash bricks","फ्लाई ऐश ईंट","fa bricks"],

    # Concrete & Mortar
    "ready mix concrete": ["rmc","ready mix","रेडी मिक्स","कंक्रीट","readymix"],
    "mortar": ["mortar","मोर्टार","गारा"],

    # Wood & Panels
    "plywood": ["plywood","प्लाईवुड","ply","marine ply","bwr","mr"],
    "laminate": ["laminate","sunmica","mica","लैमिनेट","सुनमिका"],
    "timber": ["timber","लकड़ी","sawn wood","board"],

    # Floor/Wall
    "tile": ["tile","tiles","टाइल","टाइल्स","vitrified tile","porcelain tile","wall tile","floor tile"],
    "marble": ["marble","मार्बल","sangmarmar","संगमरमर"],
    "granite": ["granite","ग्रेनाइट"],
    "kota stone": ["kota","kota stone","कोटा"],

    # Paints & Coatings
    "paint": ["paint","पेंट","emulsion","distemper","enamel","oil paint"],
    "primer": ["primer","प्राइमर"],
    "varnish": ["varnish","वार्निश"],
    "waterproofing chemical": ["waterproofing","dr fixit","डॉ फिक्सिट","damp proof"],

    # Plumbing
    "pvc pipe": ["pvc pipe","पीवीसी पाइप","upvc","cpvc"],
    "gi pipe": ["gi pipe","जीआई पाइप","galvanised pipe","iron pipe"],
    "pipe fitting": ["fitting","fittings","coupling","tee","bend","elbow","reducer","union","socket"],

    # Electrical
    "cable": ["cable","केबल","तार","wire","wires","وائر","کیبل"],
    "switch": ["switch","स्विच","switches","switchboard"],
    "light": ["light","bulb","tube light","led","लाइट"],

    # Plastics / sheeting / mesh
    "plastic": ["plastic","प्लास्टिक","پلาสตک","polythene","poly","tarp","tarpaulin","तिरपाल","plastic sheet","پلاسٹک شیٹ"],
    "mesh": ["mesh","जाली","wire mesh","chicken mesh","net"],

    # Safety / misc
    "helmet": ["helmet","हेलमेट"],
    "glove": ["glove","gloves","दस्ताने"],
}

UNITS = {
    # mass
    "kg":   ["kg","kilo","kilos","किलो","کلو"],
    "ton":  ["ton","tonne","टन","mt"],

    # count
    "pcs":  ["pcs","piece","pieces","पीस","नग","nos","no"],

    # volume
    "cum": [
        "cum","m3","घन मीटर","cubic meter","क्यूबिक मीटर","मीटर क्यूब",
        "meter cube","cubic m","cbm","क्यूब","क्यूब मीटर","کیوبک میٹر","کیوب","میٹر کیوب"
    ],
    "liter": ["liter","litre","ltr","लीटर","لیٹر"],

    # length
    "m":    ["m","meter","metre","मीटर","mtr","میٹر"],
    "ft":   ["ft","feet","फीट","running feet","rft","فٹ"],
    "inch": ["inch","in","इंच","\"","انچ"],

    # sheets / panels
    "sheet": ["sheet","शीट","patra","पत्तरा","panel","شیٹ"],

    # site colloquial
    "bag":    ["bag","bags","बैग","बोरी","bori","boriya","بیگ","بوری"],
    "trolley":["trolley","ट्रॉली","ٹرالی","ٹریلی"],
    "tractor":["tractor","ट्रैक्टर","ٹریکٹر"],
}

# Conversions (adjust to your real site numbers)
CONVERSIONS = {
    ("sand","bag"):     {"target_unit":"kg",  "factor":50.0},
    ("sand","trolley"): {"target_unit":"cum", "factor":1.5},
    ("sand","tractor"): {"target_unit":"cum", "factor":3.0},
}

# Fallback unit if none is detected
def best_unit_fallback(chunk: str) -> str:
    import re
    if re.search(r"\b(ret|reta|sand|balu|रेत|ریत|ریتا)\b", chunk):
        return "bag"
    return "kg"
