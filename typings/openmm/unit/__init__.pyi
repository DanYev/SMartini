from typing import Any

nanometer: Any
nanometers: Any
angstrom: Any
angstroms: Any
picosecond: Any
picoseconds: Any
femtosecond: Any
femtoseconds: Any
kelvin: Any
bar: Any
atmosphere: Any
molar: Any
kilojoule_per_mole: Any
kilojoules_per_mole: Any
kilocalorie_per_mole: Any
dalton: Any

def __getattr__(name: str) -> Any: ...
