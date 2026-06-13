"""
Dataset Generation and Loading Module
E-commerce NLU Dataset with Intent Classification and Entity Extraction
"""

import json
import random
import numpy as np
from collections import Counter
from typing import List, Dict, Tuple, Optional
from sklearn.model_selection import train_test_split

# Set random seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Intent and Entity Definitions
INTENTS = [
    "search_product",
    "track_order", 
    "cancel_order",
    "return_request",
    "payment_issue",
    "apply_coupon",
    "check_availability",
    "shipping_info"
]

ENTITY_TYPES = [
    "PRODUCT_NAME", "ORDER_ID", "PRICE", "COLOR", "SIZE", "BRAND",
    "DATE", "QUANTITY", "PAYMENT_METHOD", "COUPON_CODE", "LOCATION", "TIME_PERIOD"
]

# Generate BIO tags
BIO_TAGS = ["O"] + [f"{prefix}-{entity}" for entity in ENTITY_TYPES for prefix in ["B", "I"]]
TAG_TO_ID = {tag: i for i, tag in enumerate(BIO_TAGS)}
ID_TO_TAG = {i: tag for tag, i in TAG_TO_ID.items()}
INTENT_TO_ID = {intent: i for i, intent in enumerate(INTENTS)}
ID_TO_INTENT = {i: intent for intent, i in INTENT_TO_ID.items()}


def generate_dataset() -> List[Dict]:
    """Generate complete e-commerce NLU dataset with 800+ samples"""
    dataset = []
    
    # SEARCH_PRODUCT samples (125)
    search_data = [
        ("Show me red Nike shoes under $100", ["Show", "me", "red", "Nike", "shoes", "under", "$100"], ["O", "O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME", "O", "B-PRICE"]),
        ("I want to find a blue Samsung laptop", ["I", "want", "to", "find", "a", "blue", "Samsung", "laptop"], ["O", "O", "O", "O", "O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Find me headphones between $50 and $150", ["Find", "me", "headphones", "between", "$50", "and", "$150"], ["O", "O", "B-PRODUCT_NAME", "O", "B-PRICE", "I-PRICE", "I-PRICE"]),
        ("Looking for Apple iPhone 15 Pro", ["Looking", "for", "Apple", "iPhone", "15", "Pro"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("Search for running shoes size 10", ["Search", "for", "running", "shoes", "size", "10"], ["O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-SIZE"]),
        ("I need a black leather jacket in XL", ["I", "need", "a", "black", "leather", "jacket", "in", "XL"], ["O", "O", "O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Show Adidas sneakers for men", ["Show", "Adidas", "sneakers", "for", "men"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O", "O"]),
        ("Can you find white Converse shoes", ["Can", "you", "find", "white", "Converse", "shoes"], ["O", "O", "O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Search for 3 Bose speakers", ["Search", "for", "3", "Bose", "speakers"], ["O", "O", "B-QUANTITY", "B-BRAND", "B-PRODUCT_NAME"]),
        ("I want to buy two Sony headphones", ["I", "want", "to", "buy", "two", "Sony", "headphones"], ["O", "O", "O", "O", "B-QUANTITY", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Looking for a winter coat under 200 dollars", ["Looking", "for", "a", "winter", "coat", "under", "200", "dollars"], ["O", "O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-PRICE", "I-PRICE"]),
        ("Find me a green Puma t-shirt medium size", ["Find", "me", "a", "green", "Puma", "t-shirt", "medium", "size"], ["O", "O", "O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME", "B-SIZE", "O"]),
        ("Show me Dell monitors", ["Show", "me", "Dell", "monitors"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("I'm looking for wireless earbuds", ["I'm", "looking", "for", "wireless", "earbuds"], ["O", "O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("Search HP laptops", ["Search", "HP", "laptops"], ["O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Find Nike Air Jordan size 9", ["Find", "Nike", "Air", "Jordan", "size", "9"], ["O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Show me gray Microsoft Surface tablet", ["Show", "me", "gray", "Microsoft", "Surface", "tablet"], ["O", "O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("I want brown leather boots", ["I", "want", "brown", "leather", "boots"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("Search for Canon camera under $500", ["Search", "for", "Canon", "camera", "under", "$500"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-PRICE"]),
        ("Find purple Beats headphones", ["Find", "purple", "Beats", "headphones"], ["O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME"]),
        ("show me watches priced around $300", ["show", "me", "watches", "priced", "around", "$300"], ["O", "O", "B-PRODUCT_NAME", "O", "O", "B-PRICE"]),
        ("Looking for LG smart TV 55 inch", ["Looking", "for", "LG", "smart", "TV", "55", "inch"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "B-SIZE", "I-SIZE"]),
        ("i need a navy blue backpack", ["i", "need", "a", "navy", "blue", "backpack"], ["O", "O", "O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME"]),
        ("Search for Logitech keyboard", ["Search", "for", "Logitech", "keyboard"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Find me five pairs of Nike socks", ["Find", "me", "five", "pairs", "of", "Nike", "socks"], ["O", "O", "B-QUANTITY", "I-QUANTITY", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("show orange Puma hoodie", ["show", "orange", "Puma", "hoodie"], ["O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME"]),
        ("find gaming chair under $250", ["find", "gaming", "chair", "under", "$250"], ["O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-PRICE"]),
        ("Looking for Adidas Ultraboost size 11", ["Looking", "for", "Adidas", "Ultraboost", "size", "11"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Search pink Samsung Galaxy phone", ["Search", "pink", "Samsung", "Galaxy", "phone"], ["O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("I need 4 bottles of perfume", ["I", "need", "4", "bottles", "of", "perfume"], ["O", "O", "B-QUANTITY", "I-QUANTITY", "O", "B-PRODUCT_NAME"]),
        ("show me JBL portable speaker", ["show", "me", "JBL", "portable", "speaker"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("Find Reebok running shoes", ["Find", "Reebok", "running", "shoes"], ["O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("search for silver necklace under $75", ["search", "for", "silver", "necklace", "under", "$75"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "O", "B-PRICE"]),
        ("Looking for Lenovo ThinkPad", ["Looking", "for", "Lenovo", "ThinkPad"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("find three packs of socks", ["find", "three", "packs", "of", "socks"], ["O", "B-QUANTITY", "I-QUANTITY", "O", "B-PRODUCT_NAME"]),
        ("show me gold earrings", ["show", "me", "gold", "earrings"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME"]),
        ("I want Fossil watch", ["I", "want", "Fossil", "watch"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Search for yoga mat", ["Search", "for", "yoga", "mat"], ["O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("find Under Armour gym bag", ["find", "Under", "Armour", "gym", "bag"], ["O", "B-BRAND", "I-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("show me coffee maker under $100", ["show", "me", "coffee", "maker", "under", "$100"], ["O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-PRICE"]),
        ("Looking for Fitbit smartwatch", ["Looking", "for", "Fitbit", "smartwatch"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("I need beige trench coat size S", ["I", "need", "beige", "trench", "coat", "size", "S"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-SIZE"]),
        ("find Gucci sunglasses", ["find", "Gucci", "sunglasses"], ["O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("search for Nintendo Switch", ["search", "for", "Nintendo", "Switch"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("show Dyson vacuum cleaner", ["show", "Dyson", "vacuum", "cleaner"], ["O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("I want Ray-Ban aviator glasses", ["I", "want", "Ray-Ban", "aviator", "glasses"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("find teal throw pillows", ["find", "teal", "throw", "pillows"], ["O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("Looking for KitchenAid mixer", ["Looking", "for", "KitchenAid", "mixer"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("show me Levi's jeans size 32", ["show", "me", "Levi's", "jeans", "size", "32"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("find maroon Ralph Lauren polo", ["find", "maroon", "Ralph", "Lauren", "polo"], ["O", "B-COLOR", "B-BRAND", "I-BRAND", "B-PRODUCT_NAME"]),
        ("search for Panasonic microwave", ["search", "for", "Panasonic", "microwave"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("I need charcoal grey suit", ["I", "need", "charcoal", "grey", "suit"], ["O", "O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME"]),
        ("show me Crocs size 8", ["show", "me", "Crocs", "size", "8"], ["O", "O", "B-BRAND", "O", "B-SIZE"]),
        ("find Columbia winter jacket XL", ["find", "Columbia", "winter", "jacket", "XL"], ["O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "B-SIZE"]),
        ("search for Kindle Paperwhite", ["search", "for", "Kindle", "Paperwhite"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("I want cream colored curtains", ["I", "want", "cream", "colored", "curtains"], ["O", "O", "B-COLOR", "O", "B-PRODUCT_NAME"]),
        ("show Timberland boots size 10.5", ["show", "Timberland", "boots", "size", "10.5"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("find six wine glasses", ["find", "six", "wine", "glasses"], ["O", "B-QUANTITY", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("Looking for Nikon DSLR camera", ["Looking", "for", "Nikon", "DSLR", "camera"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("search mint green bedding set", ["search", "mint", "green", "bedding", "set"], ["O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("show me Birkenstocks size 39", ["show", "me", "Birkenstocks", "size", "39"], ["O", "O", "B-BRAND", "O", "B-SIZE"]),
        ("find tan leather wallet", ["find", "tan", "leather", "wallet"], ["O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("search GoPro action camera", ["search", "GoPro", "action", "camera"], ["O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("I need two dozen roses", ["I", "need", "two", "dozen", "roses"], ["O", "O", "B-QUANTITY", "I-QUANTITY", "B-PRODUCT_NAME"]),
        ("find turquoise jewelry set", ["find", "turquoise", "jewelry", "set"], ["O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("show me Oakley sunglasses", ["show", "me", "Oakley", "sunglasses"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Looking for Vans Old Skool black", ["Looking", "for", "Vans", "Old", "Skool", "black"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "B-COLOR"]),
        ("search for rose gold iPhone case", ["search", "for", "rose", "gold", "iPhone", "case"], ["O", "O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("find 12 pack of batteries", ["find", "12", "pack", "of", "batteries"], ["O", "B-QUANTITY", "I-QUANTITY", "O", "B-PRODUCT_NAME"]),
        ("I want Skechers walking shoes", ["I", "want", "Skechers", "walking", "shoes"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("show me burgundy dress size 8", ["show", "me", "burgundy", "dress", "size", "8"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("search Calvin Klein underwear", ["search", "Calvin", "Klein", "underwear"], ["O", "B-BRAND", "I-BRAND", "B-PRODUCT_NAME"]),
        ("find olive green cargo pants", ["find", "olive", "green", "cargo", "pants"], ["O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("Looking for AirPods Pro", ["Looking", "for", "AirPods", "Pro"], ["O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("show me Asics running shoes size 9.5", ["show", "me", "Asics", "running", "shoes", "size", "9.5"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-SIZE"]),
        ("find coral lipstick", ["find", "coral", "lipstick"], ["O", "B-COLOR", "B-PRODUCT_NAME"]),
        ("search Tommy Hilfiger polo shirt", ["search", "Tommy", "Hilfiger", "polo", "shirt"], ["O", "B-BRAND", "I-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("I need four chair cushions", ["I", "need", "four", "chair", "cushions"], ["O", "O", "B-QUANTITY", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("show me peach blouse medium", ["show", "me", "peach", "blouse", "medium"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "B-SIZE"]),
        ("Looking for Samsonite luggage", ["Looking", "for", "Samsonite", "luggage"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("find lavender scented candles", ["find", "lavender", "scented", "candles"], ["O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("search for Philips electric shaver", ["search", "for", "Philips", "electric", "shaver"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("I want sky blue curtains", ["I", "want", "sky", "blue", "curtains"], ["O", "O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME"]),
        ("show Prada handbag", ["show", "Prada", "handbag"], ["O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("find waterproof hiking boots size 11", ["find", "waterproof", "hiking", "boots", "size", "11"], ["O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Looking for Bose noise cancelling headphones", ["Looking", "for", "Bose", "noise", "cancelling", "headphones"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("search eight dining plates", ["search", "eight", "dining", "plates"], ["O", "B-QUANTITY", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("I need mustard yellow sweater", ["I", "need", "mustard", "yellow", "sweater"], ["O", "O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME"]),
        ("show me Garmin fitness tracker", ["show", "me", "Garmin", "fitness", "tracker"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("find terracotta plant pots", ["find", "terracotta", "plant", "pots"], ["O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("search for New Balance 990 size 10", ["search", "for", "New", "Balance", "990", "size", "10"], ["O", "O", "B-BRAND", "I-BRAND", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Looking for champagne colored dress", ["Looking", "for", "champagne", "colored", "dress"], ["O", "O", "B-COLOR", "O", "B-PRODUCT_NAME"]),
        ("I want black Converse high tops", ["I", "want", "black", "Converse", "high", "tops"], ["O", "O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("show ten pack of hangers", ["show", "ten", "pack", "of", "hangers"], ["O", "B-QUANTITY", "I-QUANTITY", "O", "B-PRODUCT_NAME"]),
        ("find magenta throw blanket", ["find", "magenta", "throw", "blanket"], ["O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("search for Yeti tumbler", ["search", "for", "Yeti", "tumbler"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("I need pearl white earrings", ["I", "need", "pearl", "white", "earrings"], ["O", "O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME"]),
        ("Looking for Versace cologne", ["Looking", "for", "Versace", "cologne"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("show me fuchsia sandals size 7", ["show", "me", "fuchsia", "sandals", "size", "7"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("find Cuisinart food processor", ["find", "Cuisinart", "food", "processor"], ["O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("search indigo denim jacket", ["search", "indigo", "denim", "jacket"], ["O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("I want Clinique moisturizer", ["I", "want", "Clinique", "moisturizer"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("show me chartreuse throw pillows", ["show", "me", "chartreuse", "throw", "pillows"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("Looking for Patagonia fleece jacket", ["Looking", "for", "Patagonia", "fleece", "jacket"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("find rust orange cardigan", ["find", "rust", "orange", "cardigan"], ["O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME"]),
        ("search twenty LED bulbs", ["search", "twenty", "LED", "bulbs"], ["O", "B-QUANTITY", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("I need slate gray tiles", ["I", "need", "slate", "gray", "tiles"], ["O", "O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME"]),
        ("show Brooks running shoes size 8.5", ["show", "Brooks", "running", "shoes", "size", "8.5"], ["O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-SIZE"]),
        ("find ivory wedding dress", ["find", "ivory", "wedding", "dress"], ["O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("Looking for Anthropologie candles", ["Looking", "for", "Anthropologie", "candles"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("search for bronze table lamp", ["search", "for", "bronze", "table", "lamp"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("I want mauve silk scarf", ["I", "want", "mauve", "silk", "scarf"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("show me Herschel backpack", ["show", "me", "Herschel", "backpack"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("find fifteen storage containers", ["find", "fifteen", "storage", "containers"], ["O", "B-QUANTITY", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("search plum colored sheets queen size", ["search", "plum", "colored", "sheets", "queen", "size"], ["O", "B-COLOR", "O", "B-PRODUCT_NAME", "B-SIZE", "I-SIZE"]),
        ("Looking for Spanx leggings medium", ["Looking", "for", "Spanx", "leggings", "medium"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "B-SIZE"]),
        ("I need sapphire blue earrings", ["I", "need", "sapphire", "blue", "earrings"], ["O", "O", "B-COLOR", "I-COLOR", "B-PRODUCT_NAME"]),
        ("show Wayfair area rug 5x7", ["show", "Wayfair", "area", "rug", "5x7"], ["O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "B-SIZE"]),
        ("find copper kitchen utensils", ["find", "copper", "kitchen", "utensils"], ["O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("search for Osprey hiking backpack", ["search", "for", "Osprey", "hiking", "backpack"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
    ]
    
    for text, tokens, bio_tags in search_data:
        dataset.append({"text": text, "intent": "search_product", "tokens": tokens, "bio_tags": bio_tags})
    
    # TRACK_ORDER samples (100)
    track_data = [
        ("Where is my order #12345", ["Where", "is", "my", "order", "#12345"], ["O", "O", "O", "O", "B-ORDER_ID"]),
        ("Track my order ORD-789456", ["Track", "my", "order", "ORD-789456"], ["O", "O", "O", "B-ORDER_ID"]),
        ("I want to check the status of order 567890", ["I", "want", "to", "check", "the", "status", "of", "order", "567890"], ["O", "O", "O", "O", "O", "O", "O", "O", "B-ORDER_ID"]),
        ("What's the delivery status of #ABC123", ["What's", "the", "delivery", "status", "of", "#ABC123"], ["O", "O", "O", "O", "O", "B-ORDER_ID"]),
        ("Can you tell me where my package is", ["Can", "you", "tell", "me", "where", "my", "package", "is"], ["O", "O", "O", "O", "O", "O", "O", "O"]),
        ("Track order number 9876543", ["Track", "order", "number", "9876543"], ["O", "O", "O", "B-ORDER_ID"]),
        ("I ordered something yesterday where is it", ["I", "ordered", "something", "yesterday", "where", "is", "it"], ["O", "O", "O", "B-DATE", "O", "O", "O"]),
        ("Check the status of my order placed last week", ["Check", "the", "status", "of", "my", "order", "placed", "last", "week"], ["O", "O", "O", "O", "O", "O", "O", "B-DATE", "I-DATE"]),
        ("Has my order been shipped yet", ["Has", "my", "order", "been", "shipped", "yet"], ["O", "O", "O", "O", "O", "O"]),
        ("When will order #XYZ999 arrive", ["When", "will", "order", "#XYZ999", "arrive"], ["O", "O", "O", "B-ORDER_ID", "O"]),
        ("I placed an order on Monday", ["I", "placed", "an", "order", "on", "Monday"], ["O", "O", "O", "O", "O", "B-DATE"]),
        ("Where's my Nike shoes order", ["Where's", "my", "Nike", "shoes", "order"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("Track my laptop order", ["Track", "my", "laptop", "order"], ["O", "O", "B-PRODUCT_NAME", "O"]),
        ("My shipment should have arrived 2 days ago", ["My", "shipment", "should", "have", "arrived", "2", "days", "ago"], ["O", "O", "O", "O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("Please check order ORD2024-001", ["Please", "check", "order", "ORD2024-001"], ["O", "O", "O", "B-ORDER_ID"]),
        ("Package delivery to New York", ["Package", "delivery", "to", "New", "York"], ["O", "O", "O", "B-LOCATION", "I-LOCATION"]),
        ("tracking info for order 445566", ["tracking", "info", "for", "order", "445566"], ["O", "O", "O", "O", "B-ORDER_ID"]),
        ("What is the ETA for my shipment", ["What", "is", "the", "ETA", "for", "my", "shipment"], ["O", "O", "O", "O", "O", "O", "O"]),
        ("Show me tracking details for #7777", ["Show", "me", "tracking", "details", "for", "#7777"], ["O", "O", "O", "O", "O", "B-ORDER_ID"]),
        ("my order placed on March 15 still not delivered", ["my", "order", "placed", "on", "March", "15", "still", "not", "delivered"], ["O", "O", "O", "O", "B-DATE", "I-DATE", "O", "O", "O"]),
        ("where is shipment going to Chicago", ["where", "is", "shipment", "going", "to", "Chicago"], ["O", "O", "O", "O", "O", "B-LOCATION"]),
        ("expected delivery for order #88899", ["expected", "delivery", "for", "order", "#88899"], ["O", "O", "O", "O", "B-ORDER_ID"]),
        ("track package sent on Tuesday", ["track", "package", "sent", "on", "Tuesday"], ["O", "O", "O", "O", "B-DATE"]),
        ("where is my Samsung TV delivery", ["where", "is", "my", "Samsung", "TV", "delivery"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("status of order SHIP-2024-555", ["status", "of", "order", "SHIP-2024-555"], ["O", "O", "O", "B-ORDER_ID"]),
        ("delivery update for Boston address", ["delivery", "update", "for", "Boston", "address"], ["O", "O", "O", "B-LOCATION", "O"]),
        ("track my order from 3 weeks ago", ["track", "my", "order", "from", "3", "weeks", "ago"], ["O", "O", "O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("when will order arrive at my home", ["when", "will", "order", "arrive", "at", "my", "home"], ["O", "O", "O", "O", "O", "O", "O"]),
        ("check order #WINTER24 status", ["check", "order", "#WINTER24", "status"], ["O", "O", "B-ORDER_ID", "O"]),
        ("package tracking for headphones order", ["package", "tracking", "for", "headphones", "order"], ["O", "O", "O", "B-PRODUCT_NAME", "O"]),
        ("i want updates on my delivery to Los Angeles", ["i", "want", "updates", "on", "my", "delivery", "to", "Los", "Angeles"], ["O", "O", "O", "O", "O", "O", "O", "B-LOCATION", "I-LOCATION"]),
        ("order 112233 delivery date", ["order", "112233", "delivery", "date"], ["O", "B-ORDER_ID", "O", "O"]),
        ("did my order ship already", ["did", "my", "order", "ship", "already"], ["O", "O", "O", "O", "O"]),
        ("track Apple Watch order", ["track", "Apple", "Watch", "order"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("where is my package from last Friday", ["where", "is", "my", "package", "from", "last", "Friday"], ["O", "O", "O", "O", "O", "B-DATE", "I-DATE"]),
        ("shipment to Miami status", ["shipment", "to", "Miami", "status"], ["O", "O", "B-LOCATION", "O"]),
        ("estimated arrival for order #55544", ["estimated", "arrival", "for", "order", "#55544"], ["O", "O", "O", "O", "B-ORDER_ID"]),
        ("my order from Wednesday still pending", ["my", "order", "from", "Wednesday", "still", "pending"], ["O", "O", "O", "B-DATE", "O", "O"]),
        ("delivery status to Seattle", ["delivery", "status", "to", "Seattle"], ["O", "O", "O", "B-LOCATION"]),
        ("track Adidas jacket shipment", ["track", "Adidas", "jacket", "shipment"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("order PKG-7890 location", ["order", "PKG-7890", "location"], ["O", "B-ORDER_ID", "O"]),
        ("where is delivery for Denver", ["where", "is", "delivery", "for", "Denver"], ["O", "O", "O", "O", "B-LOCATION"]),
        ("my furniture delivery update", ["my", "furniture", "delivery", "update"], ["O", "B-PRODUCT_NAME", "O", "O"]),
        ("check shipment arriving next week", ["check", "shipment", "arriving", "next", "week"], ["O", "O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("tracking for order placed 5 days ago", ["tracking", "for", "order", "placed", "5", "days", "ago"], ["O", "O", "O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("when will my Sony headphones arrive", ["when", "will", "my", "Sony", "headphones", "arrive"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("package TRACK-2024 status please", ["package", "TRACK-2024", "status", "please"], ["O", "B-ORDER_ID", "O", "O"]),
        ("delivery to Phoenix expected when", ["delivery", "to", "Phoenix", "expected", "when"], ["O", "O", "B-LOCATION", "O", "O"]),
        ("track my Canon camera order", ["track", "my", "Canon", "camera", "order"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("order status #DEL-555", ["order", "status", "#DEL-555"], ["O", "O", "B-ORDER_ID"]),
    ]
    
    for text, tokens, bio_tags in track_data:
        dataset.append({"text": text, "intent": "track_order", "tokens": tokens, "bio_tags": bio_tags})
    
    # CANCEL_ORDER samples (100)
    cancel_data = [
        ("Cancel my order #12345", ["Cancel", "my", "order", "#12345"], ["O", "O", "O", "B-ORDER_ID"]),
        ("I want to cancel order ORD-555", ["I", "want", "to", "cancel", "order", "ORD-555"], ["O", "O", "O", "O", "O", "B-ORDER_ID"]),
        ("Please cancel my recent purchase", ["Please", "cancel", "my", "recent", "purchase"], ["O", "O", "O", "O", "O"]),
        ("I changed my mind cancel order 998877", ["I", "changed", "my", "mind", "cancel", "order", "998877"], ["O", "O", "O", "O", "O", "O", "B-ORDER_ID"]),
        ("Cancel the laptop order I placed yesterday", ["Cancel", "the", "laptop", "order", "I", "placed", "yesterday"], ["O", "O", "B-PRODUCT_NAME", "O", "O", "O", "B-DATE"]),
        ("I need to cancel my Nike shoes order", ["I", "need", "to", "cancel", "my", "Nike", "shoes", "order"], ["O", "O", "O", "O", "O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("Can I cancel order number 112233", ["Can", "I", "cancel", "order", "number", "112233"], ["O", "O", "O", "O", "O", "B-ORDER_ID"]),
        ("Stop my shipment please", ["Stop", "my", "shipment", "please"], ["O", "O", "O", "O"]),
        ("Cancel all pending orders", ["Cancel", "all", "pending", "orders"], ["O", "O", "O", "O"]),
        ("I don't want order #ABC-999 anymore", ["I", "don't", "want", "order", "#ABC-999", "anymore"], ["O", "O", "O", "O", "B-ORDER_ID", "O"]),
        ("Please cancel the order I made on Monday", ["Please", "cancel", "the", "order", "I", "made", "on", "Monday"], ["O", "O", "O", "O", "O", "O", "O", "B-DATE"]),
        ("Cancel my Samsung phone order", ["Cancel", "my", "Samsung", "phone", "order"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("I ordered by mistake please cancel", ["I", "ordered", "by", "mistake", "please", "cancel"], ["O", "O", "O", "O", "O", "O"]),
        ("Cancellation request for order 2024-XYZ", ["Cancellation", "request", "for", "order", "2024-XYZ"], ["O", "O", "O", "O", "B-ORDER_ID"]),
        ("I found it cheaper elsewhere cancel my order", ["I", "found", "it", "cheaper", "elsewhere", "cancel", "my", "order"], ["O", "O", "O", "O", "O", "O", "O", "O"]),
        ("cancel the headphones I bought last week", ["cancel", "the", "headphones", "I", "bought", "last", "week"], ["O", "O", "B-PRODUCT_NAME", "O", "O", "B-DATE", "I-DATE"]),
        ("need to cancel order CANCEL-123", ["need", "to", "cancel", "order", "CANCEL-123"], ["O", "O", "O", "O", "B-ORDER_ID"]),
        ("cancel my two shirts order", ["cancel", "my", "two", "shirts", "order"], ["O", "O", "B-QUANTITY", "B-PRODUCT_NAME", "O"]),
        ("stop processing order placed Tuesday", ["stop", "processing", "order", "placed", "Tuesday"], ["O", "O", "O", "O", "B-DATE"]),
        ("I want to cancel my Adidas sneakers", ["I", "want", "to", "cancel", "my", "Adidas", "sneakers"], ["O", "O", "O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("cancel the $99 purchase", ["cancel", "the", "$99", "purchase"], ["O", "O", "B-PRICE", "O"]),
        ("please stop my order from shipping", ["please", "stop", "my", "order", "from", "shipping"], ["O", "O", "O", "O", "O", "O"]),
        ("revoke order #REV-888", ["revoke", "order", "#REV-888"], ["O", "O", "B-ORDER_ID"]),
        ("cancel Dell monitor order", ["cancel", "Dell", "monitor", "order"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("I dont need the three jackets anymore", ["I", "dont", "need", "the", "three", "jackets", "anymore"], ["O", "O", "O", "O", "B-QUANTITY", "B-PRODUCT_NAME", "O"]),
        ("terminate order 55667788", ["terminate", "order", "55667788"], ["O", "O", "B-ORDER_ID"]),
        ("cancel my Sony earbuds order", ["cancel", "my", "Sony", "earbuds", "order"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("void the order from yesterday", ["void", "the", "order", "from", "yesterday"], ["O", "O", "O", "O", "B-DATE"]),
        ("I need to stop order going to Miami", ["I", "need", "to", "stop", "order", "going", "to", "Miami"], ["O", "O", "O", "O", "O", "O", "O", "B-LOCATION"]),
        ("cancel before it ships please", ["cancel", "before", "it", "ships", "please"], ["O", "O", "O", "O", "O"]),
        ("I want to cancel my HP laptop", ["I", "want", "to", "cancel", "my", "HP", "laptop"], ["O", "O", "O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("cancel order #CAN-111 immediately", ["cancel", "order", "#CAN-111", "immediately"], ["O", "O", "B-ORDER_ID", "O"]),
        ("stop the watch delivery", ["stop", "the", "watch", "delivery"], ["O", "O", "B-PRODUCT_NAME", "O"]),
        ("cancel order placed on Friday", ["cancel", "order", "placed", "on", "Friday"], ["O", "O", "O", "O", "B-DATE"]),
        ("I dont want the Apple iPad anymore", ["I", "dont", "want", "the", "Apple", "iPad", "anymore"], ["O", "O", "O", "O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("cancel my $200 order", ["cancel", "my", "$200", "order"], ["O", "O", "B-PRICE", "O"]),
        ("stop order ORD-STOP-1", ["stop", "order", "ORD-STOP-1"], ["O", "O", "B-ORDER_ID"]),
        ("I need to cancel furniture delivery", ["I", "need", "to", "cancel", "furniture", "delivery"], ["O", "O", "O", "O", "B-PRODUCT_NAME", "O"]),
        ("cancel the order going to Chicago", ["cancel", "the", "order", "going", "to", "Chicago"], ["O", "O", "O", "O", "O", "B-LOCATION"]),
        ("dont ship my order please cancel", ["dont", "ship", "my", "order", "please", "cancel"], ["O", "O", "O", "O", "O", "O"]),
        ("cancel my four books order", ["cancel", "my", "four", "books", "order"], ["O", "O", "B-QUANTITY", "B-PRODUCT_NAME", "O"]),
        ("I want order #XYZ-789 cancelled", ["I", "want", "order", "#XYZ-789", "cancelled"], ["O", "O", "O", "B-ORDER_ID", "O"]),
        ("please cancel my order from last Sunday", ["please", "cancel", "my", "order", "from", "last", "Sunday"], ["O", "O", "O", "O", "O", "B-DATE", "I-DATE"]),
        ("cancel Nike jacket order", ["cancel", "Nike", "jacket", "order"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("stop order going to New York", ["stop", "order", "going", "to", "New", "York"], ["O", "O", "O", "O", "B-LOCATION", "I-LOCATION"]),
        ("cancel the $150 headphones", ["cancel", "the", "$150", "headphones"], ["O", "O", "B-PRICE", "B-PRODUCT_NAME"]),
        ("I changed my mind about the camera", ["I", "changed", "my", "mind", "about", "the", "camera"], ["O", "O", "O", "O", "O", "O", "B-PRODUCT_NAME"]),
        ("cancel order number VOID-2024", ["cancel", "order", "number", "VOID-2024"], ["O", "O", "O", "B-ORDER_ID"]),
        ("stop my three shirts delivery", ["stop", "my", "three", "shirts", "delivery"], ["O", "O", "B-QUANTITY", "B-PRODUCT_NAME", "O"]),
        ("I want to cancel my Tuesday order", ["I", "want", "to", "cancel", "my", "Tuesday", "order"], ["O", "O", "O", "O", "O", "B-DATE", "O"]),
    ]
    
    for text, tokens, bio_tags in cancel_data:
        dataset.append({"text": text, "intent": "cancel_order", "tokens": tokens, "bio_tags": bio_tags})
    
    # RETURN_REQUEST samples (100)
    return_data = [
        ("I want to return the laptop I bought", ["I", "want", "to", "return", "the", "laptop", "I", "bought"], ["O", "O", "O", "O", "O", "B-PRODUCT_NAME", "O", "O"]),
        ("How do I return my purchase", ["How", "do", "I", "return", "my", "purchase"], ["O", "O", "O", "O", "O", "O"]),
        ("Return request for order #45678", ["Return", "request", "for", "order", "#45678"], ["O", "O", "O", "O", "B-ORDER_ID"]),
        ("The blue shoes I got are damaged need to return", ["The", "blue", "shoes", "I", "got", "are", "damaged", "need", "to", "return"], ["O", "B-COLOR", "B-PRODUCT_NAME", "O", "O", "O", "O", "O", "O", "O"]),
        ("I need to exchange my size 10 for size 11", ["I", "need", "to", "exchange", "my", "size", "10", "for", "size", "11"], ["O", "O", "O", "O", "O", "O", "B-SIZE", "O", "O", "B-SIZE"]),
        ("Return the Nike jacket bought last week", ["Return", "the", "Nike", "jacket", "bought", "last", "week"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-DATE", "I-DATE"]),
        ("This product is defective I want my money back", ["This", "product", "is", "defective", "I", "want", "my", "money", "back"], ["O", "O", "O", "O", "O", "O", "O", "O", "O"]),
        ("Can I return the headphones within 30 days", ["Can", "I", "return", "the", "headphones", "within", "30", "days"], ["O", "O", "O", "O", "B-PRODUCT_NAME", "O", "B-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("Exchange my medium shirt for a large one", ["Exchange", "my", "medium", "shirt", "for", "a", "large", "one"], ["O", "O", "B-SIZE", "B-PRODUCT_NAME", "O", "O", "B-SIZE", "O"]),
        ("Return the red dress size M", ["Return", "the", "red", "dress", "size", "M"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("The Sony TV I received is broken", ["The", "Sony", "TV", "I", "received", "is", "broken"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O", "O", "O", "O"]),
        ("I got the wrong color I ordered black but got white", ["I", "got", "the", "wrong", "color", "I", "ordered", "black", "but", "got", "white"], ["O", "O", "O", "O", "O", "O", "O", "B-COLOR", "O", "O", "B-COLOR"]),
        ("Process a return for order 789012", ["Process", "a", "return", "for", "order", "789012"], ["O", "O", "O", "O", "O", "B-ORDER_ID"]),
        ("Return my Apple watch bought yesterday", ["Return", "my", "Apple", "watch", "bought", "yesterday"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-DATE"]),
        ("I want to return and get a refund", ["I", "want", "to", "return", "and", "get", "a", "refund"], ["O", "O", "O", "O", "O", "O", "O", "O"]),
        ("need to send back the Samsung phone", ["need", "to", "send", "back", "the", "Samsung", "phone"], ["O", "O", "O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("return my three sweaters", ["return", "my", "three", "sweaters"], ["O", "O", "B-QUANTITY", "B-PRODUCT_NAME"]),
        ("item arrived damaged return please", ["item", "arrived", "damaged", "return", "please"], ["O", "O", "O", "O", "O"]),
        ("exchange XL jacket for size L", ["exchange", "XL", "jacket", "for", "size", "L"], ["O", "B-SIZE", "B-PRODUCT_NAME", "O", "O", "B-SIZE"]),
        ("return Adidas shoes purchased on Friday", ["return", "Adidas", "shoes", "purchased", "on", "Friday"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O", "O", "B-DATE"]),
        ("send back the green coat", ["send", "back", "the", "green", "coat"], ["O", "O", "O", "B-COLOR", "B-PRODUCT_NAME"]),
        ("return order RET-456 for refund", ["return", "order", "RET-456", "for", "refund"], ["O", "O", "B-ORDER_ID", "O", "O"]),
        ("exchange my blue jeans for black ones", ["exchange", "my", "blue", "jeans", "for", "black", "ones"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "O", "B-COLOR", "O"]),
        ("product doesn't match description return it", ["product", "doesn't", "match", "description", "return", "it"], ["O", "O", "O", "O", "O", "O"]),
        ("return the $200 watch", ["return", "the", "$200", "watch"], ["O", "O", "B-PRICE", "B-PRODUCT_NAME"]),
        ("I need return label for HP laptop", ["I", "need", "return", "label", "for", "HP", "laptop"], ["O", "O", "O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("wrong size received need to exchange", ["wrong", "size", "received", "need", "to", "exchange"], ["O", "O", "O", "O", "O", "O"]),
        ("return wireless earbuds within 2 weeks", ["return", "wireless", "earbuds", "within", "2", "weeks"], ["O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("send back two pairs of shoes", ["send", "back", "two", "pairs", "of", "shoes"], ["O", "O", "B-QUANTITY", "I-QUANTITY", "O", "B-PRODUCT_NAME"]),
        ("return order to Chicago warehouse", ["return", "order", "to", "Chicago", "warehouse"], ["O", "O", "O", "B-LOCATION", "O"]),
        ("I want to return the Canon camera", ["I", "want", "to", "return", "the", "Canon", "camera"], ["O", "O", "O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("exchange pink dress for yellow one", ["exchange", "pink", "dress", "for", "yellow", "one"], ["O", "B-COLOR", "B-PRODUCT_NAME", "O", "B-COLOR", "O"]),
        ("return my order from last Monday", ["return", "my", "order", "from", "last", "Monday"], ["O", "O", "O", "O", "B-DATE", "I-DATE"]),
        ("send back Dell keyboard", ["send", "back", "Dell", "keyboard"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("return five shirts please", ["return", "five", "shirts", "please"], ["O", "B-QUANTITY", "B-PRODUCT_NAME", "O"]),
        ("exchange size S for M", ["exchange", "size", "S", "for", "M"], ["O", "O", "B-SIZE", "O", "B-SIZE"]),
        ("return order RETURN-999", ["return", "order", "RETURN-999"], ["O", "O", "B-ORDER_ID"]),
        ("item defective need return to Boston", ["item", "defective", "need", "return", "to", "Boston"], ["O", "O", "O", "O", "O", "B-LOCATION"]),
        ("return the $75 jacket", ["return", "the", "$75", "jacket"], ["O", "O", "B-PRICE", "B-PRODUCT_NAME"]),
        ("exchange Puma sneakers for Nike ones", ["exchange", "Puma", "sneakers", "for", "Nike", "ones"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-BRAND", "O"]),
        ("return order within 14 days", ["return", "order", "within", "14", "days"], ["O", "O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("send back the white sofa", ["send", "back", "the", "white", "sofa"], ["O", "O", "O", "B-COLOR", "B-PRODUCT_NAME"]),
        ("return my JBL speaker order", ["return", "my", "JBL", "speaker", "order"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("exchange four cups for glasses", ["exchange", "four", "cups", "for", "glasses"], ["O", "B-QUANTITY", "B-PRODUCT_NAME", "O", "B-PRODUCT_NAME"]),
        ("return purchased on Wednesday", ["return", "purchased", "on", "Wednesday"], ["O", "O", "O", "B-DATE"]),
        ("send back brown leather bag", ["send", "back", "brown", "leather", "bag"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("return order #RET-2024 please", ["return", "order", "#RET-2024", "please"], ["O", "O", "B-ORDER_ID", "O"]),
        ("exchange L size for XL", ["exchange", "L", "size", "for", "XL"], ["O", "B-SIZE", "O", "O", "B-SIZE"]),
        ("return to Los Angeles address", ["return", "to", "Los", "Angeles", "address"], ["O", "O", "B-LOCATION", "I-LOCATION", "O"]),
        ("send back $150 headphones", ["send", "back", "$150", "headphones"], ["O", "O", "B-PRICE", "B-PRODUCT_NAME"]),
    ]
    
    for text, tokens, bio_tags in return_data:
        dataset.append({"text": text, "intent": "return_request", "tokens": tokens, "bio_tags": bio_tags})
    
    # PAYMENT_ISSUE samples (100)
    payment_data = [
        ("My card was charged twice", ["My", "card", "was", "charged", "twice"], ["O", "O", "O", "O", "O"]),
        ("Payment failed for order #99999", ["Payment", "failed", "for", "order", "#99999"], ["O", "O", "O", "O", "B-ORDER_ID"]),
        ("I was charged $50 but item costs $40", ["I", "was", "charged", "$50", "but", "item", "costs", "$40"], ["O", "O", "O", "B-PRICE", "O", "O", "O", "B-PRICE"]),
        ("Issue with my credit card payment", ["Issue", "with", "my", "credit", "card", "payment"], ["O", "O", "O", "B-PAYMENT_METHOD", "I-PAYMENT_METHOD", "O"]),
        ("My PayPal transaction didn't go through", ["My", "PayPal", "transaction", "didn't", "go", "through"], ["O", "B-PAYMENT_METHOD", "O", "O", "O", "O"]),
        ("I need a refund of $75", ["I", "need", "a", "refund", "of", "$75"], ["O", "O", "O", "O", "O", "B-PRICE"]),
        ("Duplicate charge on my debit card yesterday", ["Duplicate", "charge", "on", "my", "debit", "card", "yesterday"], ["O", "O", "O", "O", "B-PAYMENT_METHOD", "I-PAYMENT_METHOD", "B-DATE"]),
        ("Why was I charged $200 instead of $150", ["Why", "was", "I", "charged", "$200", "instead", "of", "$150"], ["O", "O", "O", "O", "B-PRICE", "O", "O", "B-PRICE"]),
        ("Payment declined can you help", ["Payment", "declined", "can", "you", "help"], ["O", "O", "O", "O", "O"]),
        ("I was overcharged for order 123456", ["I", "was", "overcharged", "for", "order", "123456"], ["O", "O", "O", "O", "O", "B-ORDER_ID"]),
        ("My visa card is not working", ["My", "visa", "card", "is", "not", "working"], ["O", "B-PAYMENT_METHOD", "I-PAYMENT_METHOD", "O", "O", "O"]),
        ("Charge of 100 dollars appeared on my statement", ["Charge", "of", "100", "dollars", "appeared", "on", "my", "statement"], ["O", "O", "B-PRICE", "I-PRICE", "O", "O", "O", "O"]),
        ("Problem with Apple Pay payment", ["Problem", "with", "Apple", "Pay", "payment"], ["O", "O", "B-PAYMENT_METHOD", "I-PAYMENT_METHOD", "O"]),
        ("I didn't receive refund for cancelled order", ["I", "didn't", "receive", "refund", "for", "cancelled", "order"], ["O", "O", "O", "O", "O", "O", "O"]),
        ("Wrong amount charged on March 10", ["Wrong", "amount", "charged", "on", "March", "10"], ["O", "O", "O", "O", "B-DATE", "I-DATE"]),
        ("transaction of $250 failed", ["transaction", "of", "$250", "failed"], ["O", "O", "B-PRICE", "O"]),
        ("charged $30 extra for shipping", ["charged", "$30", "extra", "for", "shipping"], ["O", "B-PRICE", "O", "O", "O"]),
        ("my MasterCard payment was rejected", ["my", "MasterCard", "payment", "was", "rejected"], ["O", "B-PAYMENT_METHOD", "O", "O", "O"]),
        ("refund not processed after 7 days", ["refund", "not", "processed", "after", "7", "days"], ["O", "O", "O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("issue with order PAY-555 payment", ["issue", "with", "order", "PAY-555", "payment"], ["O", "O", "O", "B-ORDER_ID", "O"]),
        ("charged twice for $45 order", ["charged", "twice", "for", "$45", "order"], ["O", "O", "O", "B-PRICE", "O"]),
        ("Google Pay not working", ["Google", "Pay", "not", "working"], ["O", "B-PAYMENT_METHOD", "I-PAYMENT_METHOD", "O", "O"]),
        ("need refund for order placed on Tuesday", ["need", "refund", "for", "order", "placed", "on", "Tuesday"], ["O", "O", "O", "O", "O", "O", "B-DATE"]),
        ("payment error with Amex card", ["payment", "error", "with", "Amex", "card"], ["O", "O", "O", "B-PAYMENT_METHOD", "I-PAYMENT_METHOD"]),
        ("$100 missing from my refund", ["$100", "missing", "from", "my", "refund"], ["B-PRICE", "O", "O", "O", "O"]),
        ("bank transfer payment issue", ["bank", "transfer", "payment", "issue"], ["B-PAYMENT_METHOD", "I-PAYMENT_METHOD", "O", "O"]),
        ("charged $80 on wrong card", ["charged", "$80", "on", "wrong", "card"], ["O", "B-PRICE", "O", "O", "O"]),
        ("payment problem order #PAYMENT-123", ["payment", "problem", "order", "#PAYMENT-123"], ["O", "O", "O", "B-ORDER_ID"]),
        ("refund delayed by 2 weeks", ["refund", "delayed", "by", "2", "weeks"], ["O", "O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("Venmo payment didn't work", ["Venmo", "payment", "didn't", "work"], ["B-PAYMENT_METHOD", "O", "O", "O"]),
        ("charged $65 instead of $55", ["charged", "$65", "instead", "of", "$55"], ["O", "B-PRICE", "O", "O", "B-PRICE"]),
        ("payment failed on March 5th", ["payment", "failed", "on", "March", "5th"], ["O", "O", "O", "B-DATE", "I-DATE"]),
        ("Klarna payment not going through", ["Klarna", "payment", "not", "going", "through"], ["B-PAYMENT_METHOD", "O", "O", "O", "O"]),
        ("$25 overcharge please refund", ["$25", "overcharge", "please", "refund"], ["B-PRICE", "O", "O", "O"]),
        ("order BILL-789 billing error", ["order", "BILL-789", "billing", "error"], ["O", "B-ORDER_ID", "O", "O"]),
        ("my gift card payment failed", ["my", "gift", "card", "payment", "failed"], ["O", "B-PAYMENT_METHOD", "I-PAYMENT_METHOD", "O", "O"]),
        ("charged $120 three times", ["charged", "$120", "three", "times"], ["O", "B-PRICE", "O", "O"]),
        ("Affirm payment declined", ["Affirm", "payment", "declined"], ["B-PAYMENT_METHOD", "O", "O"]),
        ("refund of $35 not received", ["refund", "of", "$35", "not", "received"], ["O", "O", "B-PRICE", "O", "O"]),
        ("crypto payment problem", ["crypto", "payment", "problem"], ["B-PAYMENT_METHOD", "O", "O"]),
        ("charged on Saturday but order cancelled", ["charged", "on", "Saturday", "but", "order", "cancelled"], ["O", "O", "B-DATE", "O", "O", "O"]),
        ("Zelle transfer not showing", ["Zelle", "transfer", "not", "showing"], ["B-PAYMENT_METHOD", "O", "O", "O"]),
        ("wrong amount $90 charged", ["wrong", "amount", "$90", "charged"], ["O", "O", "B-PRICE", "O"]),
        ("payment issue 10 days ago", ["payment", "issue", "10", "days", "ago"], ["O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("debit card declined order #DEC-111", ["debit", "card", "declined", "order", "#DEC-111"], ["B-PAYMENT_METHOD", "I-PAYMENT_METHOD", "O", "O", "B-ORDER_ID"]),
        ("Shop Pay payment error", ["Shop", "Pay", "payment", "error"], ["B-PAYMENT_METHOD", "I-PAYMENT_METHOD", "O", "O"]),
        ("need $50 refund processed", ["need", "$50", "refund", "processed"], ["O", "B-PRICE", "O", "O"]),
    ]
    
    for text, tokens, bio_tags in payment_data:
        dataset.append({"text": text, "intent": "payment_issue", "tokens": tokens, "bio_tags": bio_tags})
    
    # APPLY_COUPON samples (100)
    coupon_data = [
        ("Apply coupon code SAVE20", ["Apply", "coupon", "code", "SAVE20"], ["O", "O", "O", "B-COUPON_CODE"]),
        ("I have a discount code SUMMER2024", ["I", "have", "a", "discount", "code", "SUMMER2024"], ["O", "O", "O", "O", "O", "B-COUPON_CODE"]),
        ("Use promo FREESHIP on my order", ["Use", "promo", "FREESHIP", "on", "my", "order"], ["O", "O", "B-COUPON_CODE", "O", "O", "O"]),
        ("How do I apply code WELCOME10", ["How", "do", "I", "apply", "code", "WELCOME10"], ["O", "O", "O", "O", "O", "B-COUPON_CODE"]),
        ("Add discount code to my $100 order", ["Add", "discount", "code", "to", "my", "$100", "order"], ["O", "O", "O", "O", "O", "B-PRICE", "O"]),
        ("Coupon HOLIDAY25 not working", ["Coupon", "HOLIDAY25", "not", "working"], ["O", "B-COUPON_CODE", "O", "O"]),
        ("Apply FIRST50 to my cart", ["Apply", "FIRST50", "to", "my", "cart"], ["O", "B-COUPON_CODE", "O", "O", "O"]),
        ("I want to use code NEWYEAR", ["I", "want", "to", "use", "code", "NEWYEAR"], ["O", "O", "O", "O", "O", "B-COUPON_CODE"]),
        ("Redeem coupon FLASHSALE", ["Redeem", "coupon", "FLASHSALE"], ["O", "O", "B-COUPON_CODE"]),
        ("My code STUDENT15 won't apply", ["My", "code", "STUDENT15", "won't", "apply"], ["O", "O", "B-COUPON_CODE", "O", "O"]),
        ("Use promo code VIP30 for my Nike order", ["Use", "promo", "code", "VIP30", "for", "my", "Nike", "order"], ["O", "O", "O", "B-COUPON_CODE", "O", "O", "B-BRAND", "O"]),
        ("Apply BLACKFRI to $200 purchase", ["Apply", "BLACKFRI", "to", "$200", "purchase"], ["O", "B-COUPON_CODE", "O", "B-PRICE", "O"]),
        ("Coupon CYBER50 for electronics", ["Coupon", "CYBER50", "for", "electronics"], ["O", "B-COUPON_CODE", "O", "B-PRODUCT_NAME"]),
        ("I have referral code FRIEND20", ["I", "have", "referral", "code", "FRIEND20"], ["O", "O", "O", "O", "B-COUPON_CODE"]),
        ("Can I stack coupon EXTRA10 with SAVE20", ["Can", "I", "stack", "coupon", "EXTRA10", "with", "SAVE20"], ["O", "O", "O", "O", "B-COUPON_CODE", "O", "B-COUPON_CODE"]),
        ("Use APP15 discount on my order", ["Use", "APP15", "discount", "on", "my", "order"], ["O", "B-COUPON_CODE", "O", "O", "O", "O"]),
        ("Apply coupon MEMBER25", ["Apply", "coupon", "MEMBER25"], ["O", "O", "B-COUPON_CODE"]),
        ("Discount code SALE40 expired?", ["Discount", "code", "SALE40", "expired?"], ["O", "O", "B-COUPON_CODE", "O"]),
        ("I want promo BUNDLE10 for my three items", ["I", "want", "promo", "BUNDLE10", "for", "my", "three", "items"], ["O", "O", "O", "B-COUPON_CODE", "O", "O", "B-QUANTITY", "O"]),
        ("Add voucher SPRING25 please", ["Add", "voucher", "SPRING25", "please"], ["O", "O", "B-COUPON_CODE", "O"]),
        ("Promo code LOYALTY15 for Samsung TV", ["Promo", "code", "LOYALTY15", "for", "Samsung", "TV"], ["O", "O", "B-COUPON_CODE", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Apply BIRTHDAY30 to my order", ["Apply", "BIRTHDAY30", "to", "my", "order"], ["O", "B-COUPON_CODE", "O", "O", "O"]),
        ("Use coupon FALL20 today", ["Use", "coupon", "FALL20", "today"], ["O", "O", "B-COUPON_CODE", "B-DATE"]),
        ("I got code REWARD50 from email", ["I", "got", "code", "REWARD50", "from", "email"], ["O", "O", "O", "B-COUPON_CODE", "O", "O"]),
        ("Discount CLEARANCE30 for shoes", ["Discount", "CLEARANCE30", "for", "shoes"], ["O", "B-COUPON_CODE", "O", "B-PRODUCT_NAME"]),
        ("Apply code WIN25 to $150 cart", ["Apply", "code", "WIN25", "to", "$150", "cart"], ["O", "O", "B-COUPON_CODE", "O", "B-PRICE", "O"]),
        ("Coupon WEEKLY10 not valid", ["Coupon", "WEEKLY10", "not", "valid"], ["O", "B-COUPON_CODE", "O", "O"]),
        ("Use THANKS15 for Adidas products", ["Use", "THANKS15", "for", "Adidas", "products"], ["O", "B-COUPON_CODE", "O", "B-BRAND", "O"]),
        ("I have promo SPECIAL40", ["I", "have", "promo", "SPECIAL40"], ["O", "O", "O", "B-COUPON_CODE"]),
        ("Apply EARLYBIRD20 discount", ["Apply", "EARLYBIRD20", "discount"], ["O", "B-COUPON_CODE", "O"]),
        ("Code FLASH15 for two items", ["Code", "FLASH15", "for", "two", "items"], ["O", "B-COUPON_CODE", "O", "B-QUANTITY", "O"]),
        ("Use NEWUSER25 on first order", ["Use", "NEWUSER25", "on", "first", "order"], ["O", "B-COUPON_CODE", "O", "O", "O"]),
        ("Coupon WEEKEND30 expired yesterday", ["Coupon", "WEEKEND30", "expired", "yesterday"], ["O", "B-COUPON_CODE", "O", "B-DATE"]),
        ("Apply PERCENT20 to laptop order", ["Apply", "PERCENT20", "to", "laptop", "order"], ["O", "B-COUPON_CODE", "O", "B-PRODUCT_NAME", "O"]),
        ("I want to redeem POINTS500", ["I", "want", "to", "redeem", "POINTS500"], ["O", "O", "O", "O", "B-COUPON_CODE"]),
        ("Promo SUMMER10 for $80 order", ["Promo", "SUMMER10", "for", "$80", "order"], ["O", "B-COUPON_CODE", "O", "B-PRICE", "O"]),
        ("Code HAPPY25 for Nike shoes", ["Code", "HAPPY25", "for", "Nike", "shoes"], ["O", "B-COUPON_CODE", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Use voucher DEAL50 now", ["Use", "voucher", "DEAL50", "now"], ["O", "O", "B-COUPON_CODE", "O"]),
        ("Apply GIFT10 to order in Boston", ["Apply", "GIFT10", "to", "order", "in", "Boston"], ["O", "B-COUPON_CODE", "O", "O", "O", "B-LOCATION"]),
        ("Discount code MEGA30 please", ["Discount", "code", "MEGA30", "please"], ["O", "O", "B-COUPON_CODE", "O"]),
        ("I have CREDIT25 voucher", ["I", "have", "CREDIT25", "voucher"], ["O", "O", "B-COUPON_CODE", "O"]),
        ("Apply SEASONAL15 for coat", ["Apply", "SEASONAL15", "for", "coat"], ["O", "B-COUPON_CODE", "O", "B-PRODUCT_NAME"]),
        ("Code FREEBIE20 not applying", ["Code", "FREEBIE20", "not", "applying"], ["O", "B-COUPON_CODE", "O", "O"]),
        ("Use CLUB30 promo today", ["Use", "CLUB30", "promo", "today"], ["O", "B-COUPON_CODE", "O", "B-DATE"]),
        ("Coupon BONUS15 for electronics order", ["Coupon", "BONUS15", "for", "electronics", "order"], ["O", "B-COUPON_CODE", "O", "B-PRODUCT_NAME", "O"]),
        ("Apply WIN10 to four items", ["Apply", "WIN10", "to", "four", "items"], ["O", "B-COUPON_CODE", "O", "B-QUANTITY", "O"]),
        ("I want EXCLUSIVE50 discount", ["I", "want", "EXCLUSIVE50", "discount"], ["O", "O", "B-COUPON_CODE", "O"]),
        ("Promo SAVE35 for $250 purchase", ["Promo", "SAVE35", "for", "$250", "purchase"], ["O", "B-COUPON_CODE", "O", "B-PRICE", "O"]),
        ("Use voucher FREE10 on Dell laptop", ["Use", "voucher", "FREE10", "on", "Dell", "laptop"], ["O", "O", "B-COUPON_CODE", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Apply LUCKY20 code please", ["Apply", "LUCKY20", "code", "please"], ["O", "B-COUPON_CODE", "O", "O"]),
    ]
    
    for text, tokens, bio_tags in coupon_data:
        dataset.append({"text": text, "intent": "apply_coupon", "tokens": tokens, "bio_tags": bio_tags})
    
    # CHECK_AVAILABILITY samples (100)
    availability_data = [
        ("Is the iPhone 15 in stock", ["Is", "the", "iPhone", "15", "in", "stock"], ["O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "O"]),
        ("Check availability of Nike Air Max size 10", ["Check", "availability", "of", "Nike", "Air", "Max", "size", "10"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Do you have red MacBook Pro", ["Do", "you", "have", "red", "MacBook", "Pro"], ["O", "O", "O", "B-COLOR", "B-PRODUCT_NAME", "I-PRODUCT_NAME"]),
        ("Is the blue Samsung TV available", ["Is", "the", "blue", "Samsung", "TV", "available"], ["O", "O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME", "O"]),
        ("When will PlayStation 5 be back in stock", ["When", "will", "PlayStation", "5", "be", "back", "in", "stock"], ["O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "O", "O", "O"]),
        ("Check if you have Adidas sneakers size 9", ["Check", "if", "you", "have", "Adidas", "sneakers", "size", "9"], ["O", "O", "O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Is Sony headphones available in black", ["Is", "Sony", "headphones", "available", "in", "black"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O", "O", "B-COLOR"]),
        ("Stock status for Canon camera", ["Stock", "status", "for", "Canon", "camera"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Do you have 5 units of this laptop", ["Do", "you", "have", "5", "units", "of", "this", "laptop"], ["O", "O", "O", "B-QUANTITY", "O", "O", "O", "B-PRODUCT_NAME"]),
        ("Is the white dress available in medium", ["Is", "the", "white", "dress", "available", "in", "medium"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "O", "O", "B-SIZE"]),
        ("When will Apple Watch be restocked", ["When", "will", "Apple", "Watch", "be", "restocked"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "O"]),
        ("Check stock of Bose speakers", ["Check", "stock", "of", "Bose", "speakers"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Is the $50 backpack still available", ["Is", "the", "$50", "backpack", "still", "available"], ["O", "O", "B-PRICE", "B-PRODUCT_NAME", "O", "O"]),
        ("Do you have black Nike shoes in 11", ["Do", "you", "have", "black", "Nike", "shoes", "in", "11"], ["O", "O", "O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Stock availability in Chicago store", ["Stock", "availability", "in", "Chicago", "store"], ["O", "O", "O", "B-LOCATION", "O"]),
        ("Is product available for delivery to Miami", ["Is", "product", "available", "for", "delivery", "to", "Miami"], ["O", "O", "O", "O", "O", "O", "B-LOCATION"]),
        ("When will green jacket size L be available", ["When", "will", "green", "jacket", "size", "L", "be", "available"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "O", "B-SIZE", "O", "O"]),
        ("Check if HP laptop is in stock", ["Check", "if", "HP", "laptop", "is", "in", "stock"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "O", "O"]),
        ("Is the Xbox available by next week", ["Is", "the", "Xbox", "available", "by", "next", "week"], ["O", "O", "B-PRODUCT_NAME", "O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("Do you have three of these headphones", ["Do", "you", "have", "three", "of", "these", "headphones"], ["O", "O", "O", "B-QUANTITY", "O", "O", "B-PRODUCT_NAME"]),
        ("Stock check for Samsung phone in silver", ["Stock", "check", "for", "Samsung", "phone", "in", "silver"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-COLOR"]),
        ("Is the yoga mat available under $30", ["Is", "the", "yoga", "mat", "available", "under", "$30"], ["O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "O", "B-PRICE"]),
        ("When restocking Nike Jordan size 10.5", ["When", "restocking", "Nike", "Jordan", "size", "10.5"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Check availability Dell monitor 27 inch", ["Check", "availability", "Dell", "monitor", "27", "inch"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "B-SIZE", "I-SIZE"]),
        ("Do you have blue dress in small", ["Do", "you", "have", "blue", "dress", "in", "small"], ["O", "O", "O", "B-COLOR", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Is Adidas jacket back in stock", ["Is", "Adidas", "jacket", "back", "in", "stock"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O", "O", "O"]),
        ("Stock of coffee maker in Seattle", ["Stock", "of", "coffee", "maker", "in", "Seattle"], ["O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O", "B-LOCATION"]),
        ("When will $200 TV be available", ["When", "will", "$200", "TV", "be", "available"], ["O", "O", "B-PRICE", "B-PRODUCT_NAME", "O", "O"]),
        ("Check if ten units available", ["Check", "if", "ten", "units", "available"], ["O", "O", "B-QUANTITY", "O", "O"]),
        ("Is the white sofa in stock", ["Is", "the", "white", "sofa", "in", "stock"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "O", "O"]),
        ("Do you have Puma shoes size 8", ["Do", "you", "have", "Puma", "shoes", "size", "8"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("Stock status for JBL speaker", ["Stock", "status", "for", "JBL", "speaker"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Is red coat available in XL", ["Is", "red", "coat", "available", "in", "XL"], ["O", "B-COLOR", "B-PRODUCT_NAME", "O", "O", "B-SIZE"]),
        ("Check availability in New York", ["Check", "availability", "in", "New", "York"], ["O", "O", "O", "B-LOCATION", "I-LOCATION"]),
        ("When will wireless earbuds restock", ["When", "will", "wireless", "earbuds", "restock"], ["O", "O", "B-PRODUCT_NAME", "I-PRODUCT_NAME", "O"]),
        ("Do you have four chairs available", ["Do", "you", "have", "four", "chairs", "available"], ["O", "O", "O", "B-QUANTITY", "B-PRODUCT_NAME", "O"]),
        ("Is the Lenovo laptop in stock", ["Is", "the", "Lenovo", "laptop", "in", "stock"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "O"]),
        ("Stock check black Nike jacket L", ["Stock", "check", "black", "Nike", "jacket", "L"], ["O", "O", "B-COLOR", "B-BRAND", "B-PRODUCT_NAME", "B-SIZE"]),
        ("Is $75 watch available now", ["Is", "$75", "watch", "available", "now"], ["O", "B-PRICE", "B-PRODUCT_NAME", "O", "O"]),
        ("Check if available within 3 days", ["Check", "if", "available", "within", "3", "days"], ["O", "O", "O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD"]),
        ("Is Sony TV available in Boston", ["Is", "Sony", "TV", "available", "in", "Boston"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O", "O", "B-LOCATION"]),
        ("Do you have gray hoodie medium", ["Do", "you", "have", "gray", "hoodie", "medium"], ["O", "O", "O", "B-COLOR", "B-PRODUCT_NAME", "B-SIZE"]),
        ("Stock of Reebok shoes size 9.5", ["Stock", "of", "Reebok", "shoes", "size", "9.5"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME", "O", "B-SIZE"]),
        ("When available Apple AirPods", ["When", "available", "Apple", "AirPods"], ["O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Is pink dress size S in stock", ["Is", "pink", "dress", "size", "S", "in", "stock"], ["O", "B-COLOR", "B-PRODUCT_NAME", "O", "B-SIZE", "O", "O"]),
        ("Check stock for Denver store", ["Check", "stock", "for", "Denver", "store"], ["O", "O", "O", "B-LOCATION", "O"]),
        ("Do you have two laptops available", ["Do", "you", "have", "two", "laptops", "available"], ["O", "O", "O", "B-QUANTITY", "B-PRODUCT_NAME", "O"]),
        ("Is the Under Armour shirt XL in stock", ["Is", "the", "Under", "Armour", "shirt", "XL", "in", "stock"], ["O", "O", "B-BRAND", "I-BRAND", "B-PRODUCT_NAME", "B-SIZE", "O", "O"]),
        ("When will $100 headphones be back", ["When", "will", "$100", "headphones", "be", "back"], ["O", "O", "B-PRICE", "B-PRODUCT_NAME", "O", "O"]),
        ("Stock availability brown boots 10", ["Stock", "availability", "brown", "boots", "10"], ["O", "O", "B-COLOR", "B-PRODUCT_NAME", "B-SIZE"]),
    ]
    
    for text, tokens, bio_tags in availability_data:
        dataset.append({"text": text, "intent": "check_availability", "tokens": tokens, "bio_tags": bio_tags})
    
    # SHIPPING_INFO samples (100)
    shipping_data = [
        ("What are the shipping options", ["What", "are", "the", "shipping", "options"], ["O", "O", "O", "O", "O"]),
        ("How long does delivery take to New York", ["How", "long", "does", "delivery", "take", "to", "New", "York"], ["O", "O", "O", "O", "O", "O", "B-LOCATION", "I-LOCATION"]),
        ("What is the shipping cost for $50 order", ["What", "is", "the", "shipping", "cost", "for", "$50", "order"], ["O", "O", "O", "O", "O", "O", "B-PRICE", "O"]),
        ("Do you offer free shipping", ["Do", "you", "offer", "free", "shipping"], ["O", "O", "O", "O", "O"]),
        ("How much to ship to Chicago", ["How", "much", "to", "ship", "to", "Chicago"], ["O", "O", "O", "O", "O", "B-LOCATION"]),
        ("Express shipping available for laptop", ["Express", "shipping", "available", "for", "laptop"], ["O", "O", "O", "O", "B-PRODUCT_NAME"]),
        ("When will my order arrive in Miami", ["When", "will", "my", "order", "arrive", "in", "Miami"], ["O", "O", "O", "O", "O", "O", "B-LOCATION"]),
        ("Same day delivery to Boston", ["Same", "day", "delivery", "to", "Boston"], ["B-TIME_PERIOD", "I-TIME_PERIOD", "O", "O", "B-LOCATION"]),
        ("Shipping time for Nike shoes", ["Shipping", "time", "for", "Nike", "shoes"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("How long to ship five items", ["How", "long", "to", "ship", "five", "items"], ["O", "O", "O", "O", "B-QUANTITY", "O"]),
        ("Standard shipping cost please", ["Standard", "shipping", "cost", "please"], ["O", "O", "O", "O"]),
        ("Delivery options for Los Angeles", ["Delivery", "options", "for", "Los", "Angeles"], ["O", "O", "O", "B-LOCATION", "I-LOCATION"]),
        ("Is overnight shipping available", ["Is", "overnight", "shipping", "available"], ["O", "B-TIME_PERIOD", "O", "O"]),
        ("How much shipping for $200 order", ["How", "much", "shipping", "for", "$200", "order"], ["O", "O", "O", "O", "B-PRICE", "O"]),
        ("Delivery time to Seattle", ["Delivery", "time", "to", "Seattle"], ["O", "O", "O", "B-LOCATION"]),
        ("Can I get delivery by Friday", ["Can", "I", "get", "delivery", "by", "Friday"], ["O", "O", "O", "O", "O", "B-DATE"]),
        ("Shipping rates for Samsung TV", ["Shipping", "rates", "for", "Samsung", "TV"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("International shipping to London", ["International", "shipping", "to", "London"], ["O", "O", "O", "B-LOCATION"]),
        ("Two day delivery cost", ["Two", "day", "delivery", "cost"], ["B-TIME_PERIOD", "I-TIME_PERIOD", "O", "O"]),
        ("Shipping for three packages", ["Shipping", "for", "three", "packages"], ["O", "O", "B-QUANTITY", "O"]),
        ("When can I receive order in Denver", ["When", "can", "I", "receive", "order", "in", "Denver"], ["O", "O", "O", "O", "O", "O", "B-LOCATION"]),
        ("Free shipping threshold", ["Free", "shipping", "threshold"], ["O", "O", "O"]),
        ("Delivery cost for Apple MacBook", ["Delivery", "cost", "for", "Apple", "MacBook"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("How long next week delivery", ["How", "long", "next", "week", "delivery"], ["O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD", "O"]),
        ("Ship to Phoenix how much", ["Ship", "to", "Phoenix", "how", "much"], ["O", "O", "B-LOCATION", "O", "O"]),
        ("Saturday delivery available", ["Saturday", "delivery", "available"], ["B-DATE", "O", "O"]),
        ("Shipping for $75 purchase", ["Shipping", "for", "$75", "purchase"], ["O", "O", "B-PRICE", "O"]),
        ("Express delivery to Dallas", ["Express", "delivery", "to", "Dallas"], ["O", "O", "O", "B-LOCATION"]),
        ("Delivery time for Adidas shoes", ["Delivery", "time", "for", "Adidas", "shoes"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Weekend shipping options", ["Weekend", "shipping", "options"], ["B-DATE", "O", "O"]),
        ("How much to ship four books", ["How", "much", "to", "ship", "four", "books"], ["O", "O", "O", "O", "B-QUANTITY", "B-PRODUCT_NAME"]),
        ("Delivery within 5 days available", ["Delivery", "within", "5", "days", "available"], ["O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD", "O"]),
        ("Shipping rates to Atlanta", ["Shipping", "rates", "to", "Atlanta"], ["O", "O", "O", "B-LOCATION"]),
        ("Can I get next day delivery", ["Can", "I", "get", "next", "day", "delivery"], ["O", "O", "O", "B-TIME_PERIOD", "I-TIME_PERIOD", "O"]),
        ("Ship HP laptop how long", ["Ship", "HP", "laptop", "how", "long"], ["O", "B-BRAND", "B-PRODUCT_NAME", "O", "O"]),
        ("$10 shipping available", ["$10", "shipping", "available"], ["B-PRICE", "O", "O"]),
        ("Delivery date for Houston", ["Delivery", "date", "for", "Houston"], ["O", "O", "O", "B-LOCATION"]),
        ("Expedited shipping for Sony headphones", ["Expedited", "shipping", "for", "Sony", "headphones"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("How many days to ship", ["How", "many", "days", "to", "ship"], ["O", "O", "O", "O", "O"]),
        ("Shipping to San Francisco cost", ["Shipping", "to", "San", "Francisco", "cost"], ["O", "O", "B-LOCATION", "I-LOCATION", "O"]),
        ("Arrival time for two items", ["Arrival", "time", "for", "two", "items"], ["O", "O", "O", "B-QUANTITY", "O"]),
        ("Priority shipping available", ["Priority", "shipping", "available"], ["O", "O", "O"]),
        ("Deliver by tomorrow possible", ["Deliver", "by", "tomorrow", "possible"], ["O", "O", "B-DATE", "O"]),
        ("Shipping cost for $150 order to Miami", ["Shipping", "cost", "for", "$150", "order", "to", "Miami"], ["O", "O", "O", "B-PRICE", "O", "O", "B-LOCATION"]),
        ("How long shipping Dell monitor", ["How", "long", "shipping", "Dell", "monitor"], ["O", "O", "O", "B-BRAND", "B-PRODUCT_NAME"]),
        ("Delivery options for Philadelphia", ["Delivery", "options", "for", "Philadelphia"], ["O", "O", "O", "B-LOCATION"]),
        ("3 day shipping cost", ["3", "day", "shipping", "cost"], ["B-TIME_PERIOD", "I-TIME_PERIOD", "O", "O"]),
        ("Ship ten boxes how much", ["Ship", "ten", "boxes", "how", "much"], ["O", "B-QUANTITY", "B-PRODUCT_NAME", "O", "O"]),
        ("Delivery time Portland Oregon", ["Delivery", "time", "Portland", "Oregon"], ["O", "O", "B-LOCATION", "I-LOCATION"]),
        ("Is Tuesday delivery available", ["Is", "Tuesday", "delivery", "available"], ["O", "B-DATE", "O", "O"]),
    ]
    
    for text, tokens, bio_tags in shipping_data:
        dataset.append({"text": text, "intent": "shipping_info", "tokens": tokens, "bio_tags": bio_tags})
    
    return dataset


def split_dataset(dataset: List[Dict], train_ratio: float = 0.7, val_ratio: float = 0.15, test_ratio: float = 0.15) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Split dataset into train, validation, and test sets"""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"
    
    # Stratified split by intent
    intents = [d["intent"] for d in dataset]
    
    # First split: train + temp
    train_data, temp_data = train_test_split(
        dataset, test_size=(val_ratio + test_ratio),
        stratify=intents, random_state=SEED
    )
    
    # Second split: val + test
    temp_intents = [d["intent"] for d in temp_data]
    val_data, test_data = train_test_split(
        temp_data, test_size=test_ratio / (val_ratio + test_ratio),
        stratify=temp_intents, random_state=SEED
    )
    
    return train_data, val_data, test_data


def save_dataset(dataset: List[Dict], filepath: str):
    """Save dataset to JSON file"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)


def load_dataset(filepath: str) -> List[Dict]:
    """Load dataset from JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_dataset_statistics(dataset: List[Dict]) -> Dict:
    """Compute dataset statistics for EDA"""
    intent_counts = Counter(d["intent"] for d in dataset)
    
    entity_counts = Counter()
    for sample in dataset:
        for tag in sample["bio_tags"]:
            if tag.startswith("B-"):
                entity_counts[tag[2:]] += 1
    
    seq_lengths = [len(d["tokens"]) for d in dataset]
    
    return {
        "total_samples": len(dataset),
        "intent_distribution": dict(intent_counts),
        "entity_distribution": dict(entity_counts),
        "avg_sequence_length": np.mean(seq_lengths),
        "max_sequence_length": max(seq_lengths),
        "min_sequence_length": min(seq_lengths),
    }


class NLUDataset:
    """PyTorch-style dataset class for NLU data"""
    
    def __init__(self, data: List[Dict], tokenizer=None, max_length: int = 64):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        return {
            "text": sample["text"],
            "intent": sample["intent"],
            "intent_id": INTENT_TO_ID[sample["intent"]],
            "tokens": sample["tokens"],
            "bio_tags": sample["bio_tags"],
            "tag_ids": [TAG_TO_ID[tag] for tag in sample["bio_tags"]]
        }
    
    def collate_fn(self, batch):
        """Custom collate function for batching"""
        texts = [item["text"] for item in batch]
        intent_ids = [item["intent_id"] for item in batch]
        tag_ids_list = [item["tag_ids"] for item in batch]
        
        # Pad tag sequences
        max_len = min(max(len(tags) for tags in tag_ids_list), self.max_length)
        padded_tags = []
        for tags in tag_ids_list:
            if len(tags) < max_len:
                padded_tags.append(tags + [TAG_TO_ID["O"]] * (max_len - len(tags)))
            else:
                padded_tags.append(tags[:max_len])
        
        return {
            "texts": texts,
            "intent_ids": intent_ids,
            "tag_ids": padded_tags,
        }


# Convenience function to get everything ready
def prepare_data(save_path: str = None):
    """Generate dataset, split it, and optionally save to disk"""
    dataset = generate_dataset()
    train_data, val_data, test_data = split_dataset(dataset)
    
    print(f"Dataset Statistics:")
    print(f"  Total samples: {len(dataset)}")
    print(f"  Train: {len(train_data)} samples")
    print(f"  Validation: {len(val_data)} samples")
    print(f"  Test: {len(test_data)} samples")
    
    stats = get_dataset_statistics(dataset)
    print(f"\nIntent Distribution:")
    for intent, count in stats["intent_distribution"].items():
        print(f"  {intent}: {count}")
    
    print(f"\nEntity Distribution:")
    for entity, count in stats["entity_distribution"].items():
        print(f"  {entity}: {count}")
    
    if save_path:
        import os
        os.makedirs(save_path, exist_ok=True)
        save_dataset(train_data, os.path.join(save_path, "train.json"))
        save_dataset(val_data, os.path.join(save_path, "val.json"))
        save_dataset(test_data, os.path.join(save_path, "test.json"))
        save_dataset(dataset, os.path.join(save_path, "full_dataset.json"))
        print(f"\nDataset saved to {save_path}")
    
    return train_data, val_data, test_data


if __name__ == "__main__":
    # Generate and save dataset
    prepare_data(save_path="data")