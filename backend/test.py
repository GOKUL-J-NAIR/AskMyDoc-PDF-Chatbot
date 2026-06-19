import os

path = input("Enter path: ")

print("Path entered:", path)
print("Exists:", os.path.exists(path))