import json
import os
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.optimize import differential_evolution
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import ChemicalFeatures
from rdkit.Chem import rdMolTransforms
from rdkit import RDConfig
from rdkit.Geometry import Point3D


def flexible_objective(params, mol, conf_id, rotatable_dihedrals, lig_feature_indices, sites_by_family, ex_coords, top_dist_matrix):
    rx, ry, rz, tx, ty, tz = params[:6]
    dihedrals = params[6:]

    conf = mol.GetConformer(conf_id)
    for i, (a1, a2, a3, a4) in enumerate(rotatable_dihedrals):
        rdMolTransforms.SetDihedralDeg(conf, a1, a2, a3, a4, dihedrals[i])

    coords = conf.GetPositions()
    center = np.mean(coords, axis=0)
    coords_centered = coords - center

    rot = Rotation.from_euler('xyz', [rx, ry, rz])
    new_coords = rot.apply(coords_centered) + [tx, ty, tz]

    clash_penalty = 0.0

    if len(ex_coords) > 0:
        ext_dists = cdist(new_coords, ex_coords)
        ext_violations = 1.1 - ext_dists
        ext_mask = ext_violations > 0
        if np.any(ext_mask):
            clash_penalty += np.sum(ext_violations[ext_mask]) * 10000.0

    int_dists = cdist(new_coords, new_coords)
    self_violations = 1.0 - int_dists

    self_clash_mask = (self_violations > 0) & (top_dist_matrix >= 3)
    if np.any(self_clash_mask):
        clash_penalty += (np.sum(self_violations[self_clash_mask]) / 2.0) * 10000.0

    score = 0.0
    for fam, site_data in sites_by_family.items():
        valid_indices = lig_feature_indices.get(fam, [])
        if not valid_indices:
            continue

        site_coords = site_data['coords']
        weights = site_data['weights']
        lig_coords = new_coords[valid_indices]

        dist_matrix = cdist(lig_coords, site_coords)
        min_dists = np.min(dist_matrix, axis=0)
        site_scores = weights * np.exp(-(min_dists / 1.25) ** 2)
        score += np.sum(site_scores)

    return -score + clash_penalty


def solve_cross_docking():
    data_path = "./data/targets.json"
    out_path = "./results/docked_poses.sdf"

    with open(data_path, 'r') as f:
        targets = json.load(f)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    writer = Chem.SDWriter(out_path)

    fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    factory = ChemicalFeatures.BuildFeatureFactory(fdefName)

    for target_id, target_data in targets.items():
        print(f"Processing {target_id}...")
        smiles = target_data['smiles']
        interaction_sites = target_data['interaction_sites']
        excluded_volumes = target_data.get('excluded_volumes', [])

        ex_coords = np.array([[ev['x'], ev['y'], ev['z']] for ev in excluded_volumes]) if excluded_volumes else np.empty((0, 3))

        sites_by_family = {}
        for site in interaction_sites:
            fam = site['family']
            if fam not in sites_by_family:
                sites_by_family[fam] = {'coords': [], 'weights': []}
            sites_by_family[fam]['coords'].append([site['x'], site['y'], site['z']])
            sites_by_family[fam]['weights'].append(site['weight'])

        for fam in sites_by_family:
            sites_by_family[fam]['coords'] = np.array(sites_by_family[fam]['coords'])
            sites_by_family[fam]['weights'] = np.array(sites_by_family[fam]['weights'])

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue

        mol_h = Chem.AddHs(mol)
        AllChem.EmbedMultipleConfs(mol_h, numConfs=20, randomSeed=42)
        AllChem.MMFFOptimizeMoleculeConfs(mol_h, maxIters=100)
        mol = Chem.RemoveHs(mol_h)

        top_dist_matrix = Chem.GetDistanceMatrix(mol)

        feats = factory.GetFeaturesForMol(mol)
        lig_feature_indices = {'Donor': [], 'Acceptor': [], 'Hydrophobe': [], 'Aromatic': []}
        for f in feats:
            fam = 'Hydrophobe' if f.GetFamily() == 'LumpedHydrophobe' else f.GetFamily()
            if fam in lig_feature_indices:
                for idx in f.GetAtomIds():
                    if idx not in lig_feature_indices[fam]:
                        lig_feature_indices[fam].append(idx)

        rotatable_dihedrals = []
        for bond in mol.GetBonds():
            if not bond.IsInRing() and bond.GetBondType() == Chem.rdchem.BondType.SINGLE:
                a2 = bond.GetBeginAtomIdx()
                a3 = bond.GetEndAtomIdx()
                if mol.GetAtomWithIdx(a2).GetDegree() > 1 and mol.GetAtomWithIdx(a3).GetDegree() > 1:
                    a1 = [n.GetIdx() for n in mol.GetAtomWithIdx(a2).GetNeighbors() if n.GetIdx() != a3][0]
                    a4 = [n.GetIdx() for n in mol.GetAtomWithIdx(a3).GetNeighbors() if n.GetIdx() != a2][0]
                    rotatable_dihedrals.append((a1, a2, a3, a4))

        if interaction_sites:
            site_coords_all = np.array([[s['x'], s['y'], s['z']] for s in interaction_sites])
            site_center = np.mean(site_coords_all, axis=0)
        else:
            site_center = np.array([0.0, 0.0, 0.0])

        bounds = [
            (0, 2 * np.pi), (0, 2 * np.pi), (0, 2 * np.pi),
            (site_center[0] - 8, site_center[0] + 8),
            (site_center[1] - 8, site_center[1] + 8),
            (site_center[2] - 8, site_center[2] + 8)
        ]
        for _ in rotatable_dihedrals:
            bounds.append((0, 360))

        best_score = -1.0
        best_coords = None
        best_conf_id = -1
        max_possible_score = sum(s['weight'] for s in interaction_sites)

        for conf in mol.GetConformers():
            res = differential_evolution(
                flexible_objective, bounds,
                args=(mol, conf.GetId(), rotatable_dihedrals, lig_feature_indices, sites_by_family, ex_coords, top_dist_matrix),
                maxiter=50, popsize=15, mutation=(0.5, 1.0), recombination=0.7
            )

            rx, ry, rz, tx, ty, tz = res.x[:6]
            dihedrals = res.x[6:]

            for i, (a1, a2, a3, a4) in enumerate(rotatable_dihedrals):
                rdMolTransforms.SetDihedralDeg(conf, a1, a2, a3, a4, dihedrals[i])

            coords = conf.GetPositions()
            center = np.mean(coords, axis=0)
            coords_centered = coords - center
            rot = Rotation.from_euler('xyz', [rx, ry, rz])
            new_coords = rot.apply(coords_centered) + [tx, ty, tz]

            clash = False
            if len(ex_coords) > 0 and np.any(cdist(new_coords, ex_coords) < 1.1):
                clash = True
            if not clash and np.any((cdist(new_coords, new_coords) < 1.0) & (top_dist_matrix >= 3)):
                clash = True

            if not clash:
                real_score = -res.fun
                if real_score > best_score:
                    best_score = real_score
                    best_coords = new_coords
                    best_conf_id = conf.GetId()

        mol.SetProp("_Name", target_id)

        if best_coords is None:
            print(f"  -> [FAILED] No clash-free pose found. Skipping SDF write.")
        else:
            final_conf = mol.GetConformer(best_conf_id)
            for i in range(mol.GetNumAtoms()):
                x, y, z = best_coords[i]
                final_conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))

            pct = (best_score / max_possible_score) * 100
            mol.SetProp("Docking_Score", f"{best_score:.2f}")
            mol.SetProp("Score_Pct", f"{pct:.1f}%")

            writer.write(mol, confId=best_conf_id)

    writer.close()
    print(f"\nPipeline complete. Valid poses saved to: {out_path}")


if __name__ == "__main__":
    solve_cross_docking()