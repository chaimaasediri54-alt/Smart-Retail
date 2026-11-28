
from models import CheckoutSystem

app = CheckoutSystem()

# Product indices (0-based)
original = [0, 21, 30, 41, 53, 70, 96, 107, 151, 163, 193]

reversed_sequence = list(reversed(original))

same_department = [0, 1, 2, 3, 4, 5]

tests = {
    "Original sequence": original,
    "Reversed sequence": reversed_sequence,
    "Same department": same_department
}

print("GRU SEQUENCE TEST")
print("-" * 40)

for name, products in tests.items():
    score = app.sequence_score(products)
    print(f"{name}: {score:.6f}")

print("-" * 40)
print("GRU test completed successfully.")
