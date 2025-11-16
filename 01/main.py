import sys
from config import load_dotenv
from transformers import summarize, bullet_points, rewrite, generate_title

load_dotenv()

def read_input():
    if len(sys.argv) > 1:
        filename = sys.argv[1]
        with open(filename, "r", encoding="utf-8") as f:
            return f.read()
    else:
        return input("Enter text:\n> ")

def main():
  text = read_input()
  print("\n=== Summary ===")
  print(summarize(text))
  print("\n=== Bullet Points ===")
  print(bullet_points(text))
  print("\n=== Rewritten Text ===")
  print(rewrite(text))
  print("\n=== Title ===")
  print(generate_title(text))

if __name__ == "__main__":
  main()
