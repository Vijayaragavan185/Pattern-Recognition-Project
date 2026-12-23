"""Generate a deterministic, explicitly synthetic workflow example (not benchmark data)."""
from pathlib import Path
import csv


def main():
    path = Path(__file__).with_name('synthetic_can.csv')
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp','can_id','dlc','data','flag'])
        for i in range(1500):
            injected = 500 <= i < 1000 and i % 2 == 0
            cid = '000' if injected else ['316','43f','164','329','18f'][i % 5]
            payload = '0000000000000000' if injected else '1020304050607080'
            writer.writerow([f'{i*.0002:.6f}',cid,8,payload,'T' if injected else 'R'])
    print(path)


if __name__ == '__main__':
    main()
