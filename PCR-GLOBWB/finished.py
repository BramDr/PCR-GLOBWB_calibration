import pathlib as pl
import re

def finished(job_file: pl.Path) -> bool:
    job = job_file.read_text()
    
    configuration_file = re.search(r"configuration_file=(\S+)", job)
    assert configuration_file is not None
    configuration_file = configuration_file.group(1)
    
    configuration_file = pl.Path(configuration_file)
    assert configuration_file.exists()
    configuration = configuration_file.read_text()
    
    end_time = re.search(r"endTime\s+=\s+(\S+)", configuration)
    assert end_time is not None
    end_time = end_time.group(1)
    
    output_dir = re.search(r"outputDir\s+=\s+(\S+)", configuration)
    assert output_dir is not None
    output_dir = output_dir.group(1)
    
    output_dir = pl.Path(output_dir)
    states_dir = output_dir / "states"
    if not states_dir.exists():
        return False
    
    state_files = states_dir.rglob(f"*_{end_time}.map")
    state_file = next(state_files, None)
    if state_file is None:
        return False
    
    return True
