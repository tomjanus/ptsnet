import numpy as np
import os, subprocess
from pathlib import Path

def run_shell(command):
    subprocess.run(command.split(' '))

def get_root_path():
    """Return the filesystem path to the installed PTSNET package."""
    return str(Path(__file__).resolve().parents[1])

def get_examples_path():
    return os.path.join(get_root_path(), 'examples')

def get_example_path(example_name):
    ename = example_name
    if not example_name.lower().endswith('.inp'):
        ename = ename.upper()
        ename += '.inp'
    return os.path.join(get_examples_path(), ename)

def walk(folder_structure, root_path):
    paths = []

    if type(folder_structure) == dict:
        for ff in folder_structure:
            paths.extend(walk(folder_structure[ff], os.path.join(root_path, ff)))
    elif type(folder_structure) in (list, tuple):
        for ff in folder_structure:
            paths.extend(walk(ff, root_path))
    elif type(folder_structure) == int:
        new_root_path = os.path.join(root_path, str(folder_structure))
        paths.append(new_root_path)

    return paths

def export_time_series(times, data, path):
    '''
        data is a dictionary
    '''
    labels = ['Time']; results = []

    for label in data:
        labels.append(label)
        results.append(data[label])
    header = ','.join(labels)
    np.savetxt(path, list(zip(times, *results)), delimiter=',', header=header, comments='')
