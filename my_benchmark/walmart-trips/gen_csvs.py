# Input and output file paths

def gen_csvs():

    input_file = "hyperedges-walmart-trips.txt"
    output_file = "edges.csv"

    with open(input_file, "r") as infile, open(output_file, "w") as outfile:

        outfile.write("edge_id,start_node_id,end_node_id\n")
        idx = 1
        for  line in infile:
            # Strip whitespace and split by comma
            parts = line.strip().split(";")

            # Check if there are exactly two numbers
            if len(parts) == 2:
                # Validate if both parts are numbers
                try:
                    float(parts[0])
                    float(parts[1])
                    outfile.write(f"{idx},{parts[0]},{parts[1]}\n")
                    idx+=1
                except ValueError:
                    continue  # Skip lines where values are not numbers
    input_file = "edges.csv"
    output_file = "edges-short.csv"
    max_lines = 1000

    with open(input_file, "r") as src, open(output_file, "w") as dst:
        for i, line in enumerate(src):
            if i >= max_lines:
                break
            dst.write(line)

    input_file = "hyperedges-walmart-trips.txt"
    output_file = "hyperedges.csv"

    with open(input_file, "r") as infile, open(output_file, "w") as outfile:

        outfile.write("hyperedge_id,node_id\n")
        idx = 1
        for  line in infile:
            parts = line.strip().split(";")
            # if len(parts) > 2:
            try:
                outfile.write(f"{idx},{line}")
                idx+=1
            except ValueError:
                continue  # Skip lines where values are not numbers


    input_file = "hyperedges.csv"
    output_file = "hyperedges-short.csv"
    max_lines = 1000

    with open(input_file, "r") as src, open(output_file, "w") as dst:
        for i, line in enumerate(src):
            if i >= max_lines:
                break
            dst.write(line)

    input_file = "node-labels-walmart-trips.txt"  # Your input file
    output_file = "nodes.csv"  # Output file with header and IDs

    with open(input_file, "r") as infile, open(output_file, "w") as outfile:
        # Write header
        outfile.write("node_id,label_id\n")

        # Enumerate each line with an index
        for idx, line in enumerate(infile):
            number = line.strip()
            if number:  # Skip empty lines
                outfile.write(f"{idx+1},{number}\n")

if __name__ == "__main__":
    gen_csvs()