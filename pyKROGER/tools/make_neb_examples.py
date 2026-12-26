"""Writes the NEB example files of tests/reference/neb with each tool's own code.

Needs atomate2 (with jobflow, emmet-core), pymatgen and pymatgen-analysis-diffusion:
    pip install atomate2 pymatgen-analysis-diffusion
Run from anywhere: python tools/make_neb_examples.py

Files written (see tests/reference/neb/README.md):
  atomate2_ase_emt_Cu_vacancy_job.json  a real atomate2 run: EmtNebFromImagesMaker (ASE NEB with the EMT
                                         potential) on a vacancy hop in a 32-site fcc Cu cell; the jobflow
                                         job document of the NEB job, output = emmet NebResult
  pymatgen_NEBAnalysis_Cu_vacancy.json  the same images and energies as a pymatgen NEBAnalysis
  atomate2_NebTaskDoc_CdTe_VCd.json     emmet NebTaskDoc (the VASP NEB schema of atomate2) made with emmet's own
                                         class from a V_Cd hop in a 64-site CdTe cell; MADE-UP energies, charge -2
  atomate2_NebPathwayResult_CdTe_Cdi.json  emmet NebPathwayResult (ApproxNEB schema) with one Cd_i hop between the
                                         two tetrahedral sites (Td with Te neighbours to Td with Cd
                                         neighbours); MADE-UP energies
  atomate2_intermediate_images_CdTe.json  emmet NebIntermediateImagesDoc: image energies without the endpoints
  diffusion_MigrationGraph_LiF.json.gz  pymatgen-analysis-diffusion MigrationGraph of Li in rock-salt LiF with a
                                         MADE-UP barrier added to its unique hop (add_data_to_similar_edges)
  diffusion_summary_LiF.json            the same graph's get_summary_dict(added_keys=['barrier'])
"""

import gzip
import os

import numpy as np
from monty.serialization import dumpfn
from pymatgen.core import Lattice, Structure

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'tests', 'reference', 'neb')


def cu_vacancy_run():
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.optimize import BFGS
    from atomate2.ase.neb import EmtNebFromImagesMaker
    from jobflow import JobStore, run_locally
    from maggma.stores import MemoryStore
    from pymatgen.io.ase import AseAtomsAdaptor

    cell = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((2, 2, 2))
    start = cell.copy()
    del start[0]
    neighbour = int(np.argsort(np.linalg.norm(cell.positions[1:] - cell.positions[0], axis=1))[0])
    end = cell.copy()
    end.positions[neighbour + 1] = cell.positions[0]
    del end[0]
    for atoms in (start, end):
        atoms.calc = EMT()
        BFGS(atoms, logfile=None).run(fmax=0.02)
    adaptor = AseAtomsAdaptor()
    endpoints = [adaptor.get_structure(start), adaptor.get_structure(end)]
    images = endpoints[0].interpolate(endpoints[1], nimages=6)
    maker = EmtNebFromImagesMaker(neb_kwargs={'climb': True}, steps=300)
    job = maker.make(images)
    store = JobStore(MemoryStore())
    run_locally(job, store=store, create_folders=True, root_dir='/tmp/neb_emt_run', ensure_success=True)
    document = store.query_one({'uuid': job.uuid}, load=True)
    document.pop('_id', None)
    dumpfn(document, os.path.join(OUT, 'atomate2_ase_emt_Cu_vacancy_job.json'), indent=1)
    output = document['output']
    return output


def nebanalysis(output):
    from emmet.core.neb import NebResult
    from pymatgen.analysis.transition_state import NEBAnalysis

    result = NebResult(**output) if isinstance(output, dict) else output
    structures = result.images
    r = [0.0]
    for a, b in zip(structures[:-1], structures[1:]):
        d = np.linalg.norm(b.lattice.get_cartesian_coords(
            ((np.array(b.frac_coords) - np.array(a.frac_coords)) + 0.5) % 1.0 - 0.5), axis=1)
        r.append(r[-1] + float(np.sqrt(np.sum(d ** 2))))
    analysis = NEBAnalysis(r, result.energies, np.zeros(len(structures)), structures)
    dumpfn(analysis, os.path.join(OUT, 'pymatgen_NEBAnalysis_Cu_vacancy.json'), indent=1)


def cdte_cell():
    a = 6.48
    cell = Structure.from_spacegroup('F-43m', Lattice.cubic(a), ['Cd', 'Te'], [[0, 0, 0], [0.25, 0.25, 0.25]])
    return cell * (2, 2, 2)


def path(start, end, n_images):
    return start.interpolate(end, nimages=n_images + 1)


def cdte_vacancy():
    from emmet.core.neb import NebMethod, NebTaskDoc

    cell = cdte_cell()
    cd = [k for k, s in enumerate(cell) if s.specie.symbol == 'Cd']
    first = cd[0]
    distances = [cell.get_distance(first, k) for k in cd]
    second = cd[int(np.argsort(distances)[1])]
    start = cell.copy()
    start.remove_sites([first])
    end = cell.copy()
    end.replace(second, 'Cd', cell[first].frac_coords)
    end.remove_sites([first])
    images = path(start, end, 5)
    for image in images:
        image.set_charge(-2)
    barrier = 1.35                       # made up
    x = np.linspace(0, 1, len(images))
    energies = list(-220.0 + barrier * np.sin(np.pi * x) ** 2)
    doc = NebTaskDoc(images=images, initial_images=images, energies=energies, image_indices=list(range(len(images))),
                     neb_method=NebMethod.CLIMBING_IMAGE, state='successful', tags=['CdTe', 'V_Cd', 'q=-2'],
                     identifier='V_Cd-2 nearest-neighbour hop (made-up energies)', dir_name='/made/up/V_Cd_q-2')
    dumpfn(doc, os.path.join(OUT, 'atomate2_NebTaskDoc_CdTe_VCd.json'), indent=1)
    intermediate = __import__('emmet.core.neb', fromlist=['NebIntermediateImagesDoc']).NebIntermediateImagesDoc(
        energies=energies[1:-1], images=images[1:-1], dir_name='/made/up/V_Cd_q-2', neb_method=NebMethod.STANDARD)
    dumpfn(intermediate, os.path.join(OUT, 'atomate2_intermediate_images_CdTe.json'), indent=1)


def cdte_interstitial():
    from emmet.core.neb import NebMethod, NebPathwayResult, NebResult

    cell = cdte_cell()                                  # 2x2x2 conventional cells: supercell = conventional / 2
    start = cell.copy()
    start.append('Cd', [0.25, 0.25, 0.25])              # conventional (1/2, 1/2, 1/2): Td site with four Te neighbours
    end = cell.copy()
    end.append('Cd', [0.375, 0.375, 0.375])             # conventional (3/4, 3/4, 3/4): Td site with four Cd neighbours
    images = path(start, end, 4)
    x = np.linspace(0, 1, len(images))
    energies = list(-230.0 + 0.62 * np.sin(np.pi * x) ** 2 + 0.25 * x)   # made up; end 0.25 eV higher
    hop = NebResult(images=images, initial_images=images, energies=energies, neb_method=NebMethod.APPROX,
                    state='successful', image_indices=list(range(len(images))))
    pathway = NebPathwayResult(hops={'0+1': hop}, host_structure=cell, active_species='Cd',
                               identifier='Cd_i Td(Te) to Td(Cd) (made-up energies)')
    dumpfn(pathway, os.path.join(OUT, 'atomate2_NebPathwayResult_CdTe_Cdi.json'), indent=1)


def lif_graph():
    from pymatgen.analysis.diffusion.neb.full_path_mapper import MigrationGraph

    lif = Structure.from_spacegroup('Fm-3m', Lattice.cubic(4.03), ['Li', 'F'], [[0, 0, 0], [0.5, 0.5, 0.5]])
    graph = MigrationGraph.with_distance(lif, migrating_specie='Li', max_distance=3.0)
    for label in graph.unique_hops:
        graph.add_data_to_similar_edges(label, {'barrier': 0.71})      # made up
    dumpfn(graph, os.path.join(OUT, 'diffusion_MigrationGraph_LiF.json'), indent=1)
    dumpfn(graph.get_summary_dict(added_keys=['barrier', 'hop_distance']),
           os.path.join(OUT, 'diffusion_summary_LiF.json'), indent=1)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    output = cu_vacancy_run()
    nebanalysis(output)
    cdte_vacancy()
    cdte_interstitial()
    lif_graph()
    graph = os.path.join(OUT, 'diffusion_MigrationGraph_LiF.json')
    with open(graph, 'rb') as source, gzip.open(graph + '.gz', 'wb') as target:
        target.write(source.read())
    os.remove(graph)
    print('written to', os.path.abspath(OUT))
