import csv
import re
from app.physics.geometry import DEFAULT_GEOMETRY

def get_inputs()-> list[dict]:
    with open("data/demo_inputs.csv", newline="") as stream:
        reader = csv.reader(stream, delimiter=",")
        input = []
        fields = []
        for i, row in enumerate(reader):
            if i==0:
                fields = row.copy()
                continue
            case = dict()
            pos_array = [] # save positions of sensors
            temp_array = [] # save readings of sensors
            for j, f in enumerate(fields):
                if re.fullmatch(r"S(\d)",f):
                    idx = int(re.findall(r"S(\d)",f)[0])
                    pos_array.append(DEFAULT_GEOMETRY.sensor(idx).position)
                    temp_array.append(row[j])
                else:
                    case[fields[j]] = row[j]
            case["sensor_positions_mm"] = pos_array
            case["sensor_reading_degC"] = temp_array
            input.append(case)
    return input


if __name__ == "__main__":
    print(get_inputs())