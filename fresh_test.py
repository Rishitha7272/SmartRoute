import redis
import requests

redis.Redis().flushall()  # start from an empty cache
URL = "http://localhost:3000/chat"

SHOULD_HIT = [  # same question, reworded: should be served from the cache
    ("How many continents are there?", "What is the number of continents in the world?"),
    ("Why do we have seasons?", "What causes the seasons on Earth?"),
    ("What is the tallest building in the world?", "Which building is the tallest on the planet?"),
    ("How does photosynthesis work?", "Explain the process of photosynthesis."),
    ("Who invented the telephone?", "Who was the inventor of the telephone?"),
    ("What is the chemical formula of water?", "What is water's chemical formula?"),
    ("How far is the Moon from Earth?", "What is the distance between the Earth and the Moon?"),
    ("What is the largest mammal?", "Which mammal is the biggest?"),
    ("What does DNA stand for?", "What is the full form of DNA?"),
    ("How do vaccines work?", "Explain how vaccines work."),
    ("What is the function of the heart?", "What does the heart do in the body?"),
    ("Who painted the ceiling of the Sistine Chapel?", "Which artist painted the Sistine Chapel ceiling?"),
    ("What is inflation in economics?", "Can you explain what inflation means in economics?"),
    ("What is the square root of 81?", "Find the square root of 81."),
    ("How many days are in a leap year?", "How many days does a leap year have?"),
    ("What is the main language spoken in Brazil?", "Which language do most people in Brazil speak?"),
    ("What is the speed of light?", "How fast does light travel?"),
    ("Why is the ocean salty?", "What makes seawater salty?"),
    ("What is machine learning?", "Can you tell me what machine learning is?"),
    ("What is the freezing point of water in Celsius?", "At what temperature in Celsius does water freeze?"),
]

MUST_MISS = [  # different question (different answer): must NOT be served from the cache
    ("Who was the first person to walk on the Moon?", "Who was the second person to walk on the Moon?"),
    ("What is the capital of Germany?", "What is the capital of Italy?"),
    ("How many legs does a spider have?", "How many legs does an insect have?"),
    ("What is the boiling point of water in Celsius?", "What is the boiling point of water in Kelvin?"),
    ("Who wrote The Odyssey?", "Who wrote The Iliad?"),
    ("What is the largest ocean on Earth?", "What is the smallest ocean on Earth?"),
    ("Which planet is closest to the Sun?", "Which planet is farthest from the Sun?"),
    ("Who was the first President of the United States?", "Who was the sixteenth President of the United States?"),
    ("How many sides does a hexagon have?", "How many sides does an octagon have?"),
    ("Is the Earth bigger than the Moon?", "Is the Moon bigger than the Earth?"),
    ("What is the symbol for sodium?", "What is the symbol for potassium?"),
    ("In what year did the Titanic sink?", "In what year was the Titanic launched?"),
    ("What is the speed of light in a vacuum?", "What is the speed of sound in air?"),
    ("Which is the longest river in Asia?", "Which is the longest river in Africa?"),
    ("What is the plural of mouse?", "What is the plural of goose?"),
    ("Does water boil at a lower temperature at high altitude?", "Does water boil at a higher temperature at high altitude?"),
    ("Who directed Jaws?", "Who directed Titanic?"),
    ("How many hours are in two days?", "How many hours are in three days?"),
    ("What is the opposite of hot?", "What is the opposite of cold?"),
    ("What is the capital city of the state of California?", "What is the capital city of the state of Texas?"),
]


def ask(p):
    return requests.post(URL, json={"prompt": p, "tier": "small"}, timeout=300).json()


print("SHOULD HIT (reworded questions)")
missed = []
for a, b in SHOULD_HIT:
    ask(a)
    d = ask(b)
    ok = d["cache"] == "semantic_hit"
    if not ok:
        missed.append((a, b))
    print(f"  {'hit ' if ok else 'MISS'}  {d.get('similarity', '-')}  {a}  |  {b}")

print("\nMUST MISS (different questions)")
wrong = []
for a, b in MUST_MISS:
    ask(a)
    d = ask(b)
    bad = d["cache"] != "miss"
    if bad:
        wrong.append((a, b))
    print(f"  {'WRONG HIT' if bad else 'ok       '}  {a}  |  {b}")
    if bad:
        print("      served:", d["answer"][:80].replace("\n", " "))

print(f"\nReworded questions served from the cache: {len(SHOULD_HIT) - len(missed)}/{len(SHOULD_HIT)}")
print(f"Different questions wrongly served from the cache: {len(wrong)}/{len(MUST_MISS)}")