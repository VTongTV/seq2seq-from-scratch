def print_comparison_table(rows):
    headers = ["method", "test bleu (ntst14)"]
    name_width = max([len(str(name)) for name, _ in rows] + [len(headers[0])]) + 2
    col_width = 20
    line = "+" + "-" * name_width + "+" + "-" * col_width + "+"
    print(line)
    print("| " + headers[0].ljust(name_width - 2) + " | " + headers[1].ljust(col_width - 2) + " |")
    print(line)
    for name, bleu in rows:
        print("| " + str(name).ljust(name_width - 2) + " | " + f"{bleu:.2f}".ljust(col_width - 2) + " |")
    print(line)