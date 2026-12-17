## train.py

import argparse, os
import torch
from torch import nn
import numpy as np
import time
import pandas as pd
from sklearn.utils import shuffle
from model import GAT, SiameseNet, ResourceConceptPredictNet, ResourceDependencyPredictNet
from utils import set_seed, evaluate
from load_data import load_data

parser = argparse.ArgumentParser()
parser.add_argument('--in_channels', type=int, default=300, help='Input channel size for GAT')
parser.add_argument('--out_channels1', type=int, default=128, help='Output channel size for first GAT layer')
parser.add_argument('--out_channels2', type=int, default=512, help='Output channel size for second GAT layer')
parser.add_argument('--epochs', type=int, default=500, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=4, help='Batch size for training')
parser.add_argument('--alpha', type=float, default=0.5, help='Alpha value for loss weighting')
parser.add_argument('--beta', type=float, default=0.5, help='Beta value for loss weighting')
parser.add_argument('--lr', type=float, default=0.000001, help='Learning rate')
parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
parser.add_argument('--seed', type=int, default=25, help='Random seed')
parser.add_argument('--split_dir', type=str, default='data/train_test_data/MOOC', help='folder with depend_on_c_data_{train,val,test}.csv')
parser.add_argument('--tag', type=str, default='authors', help='run tag')
parser.add_argument('--out_dir', type=str, default='v45_out', help='output folder')
# v50: resumable runs for the 12-hour Kaggle limit (model, data, hyperparameters and selection rule unchanged)
parser.add_argument('--max_hours', type=float, default=1e9, help='stop after the epoch that passes this wall time; state is saved')
parser.add_argument('--debug_n', type=int, default=0, help='test only: use the first n training and validation pairs')
args = parser.parse_args()


def train(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    # Load data
    data, homogeneous_data = load_data(device)
    r_contain_c_train = pd.read_csv('data/train_test_data/MOOC/r_contain_c_data_train.csv', header=0)
    r_contain_c_val = pd.read_csv('data/train_test_data/MOOC/r_contain_c_data_val.csv', header=0)
    r_depend_on_r_train = pd.read_csv('data/train_test_data/MOOC/depend_on_r_data_train.csv', header=0)
    r_depend_on_r_val = pd.read_csv('data/train_test_data/MOOC/depend_on_r_data_val.csv', header=0)
    train_data_df = pd.read_csv(f"{args.split_dir}/depend_on_c_data_train.csv", header=0)
    val_data_df = pd.read_csv(f"{args.split_dir}/depend_on_c_data_val.csv", header=0)
    if args.debug_n: train_data_df, val_data_df = train_data_df.head(args.debug_n), val_data_df.head(args.debug_n)
    train_data = [tuple(x) for x in train_data_df.to_numpy()]
    val_data = [tuple(x) for x in val_data_df.to_numpy()]
    concept_df = pd.read_csv('data/preprocess_data/MOOC/concepts_index.csv', header=None)
    num_concepts = len(concept_df)

    # Initialize models
    gat = GAT(in_channels=args.in_channels, out_channels1=args.out_channels1, out_channels2=args.out_channels2).to(
        device)
    siamesenet = SiameseNet(input_dim=args.out_channels2).to(device)
    resource_concept_predictNet = ResourceConceptPredictNet(input_dim=args.out_channels2).to(device)
    resource_dependency_predictNet = ResourceDependencyPredictNet(input_dim=args.out_channels2).to(device)

    # Set up optimizer and loss function
    optimizer = torch.optim.Adam(
        list(gat.parameters())
        + list(siamesenet.parameters())
        + list(resource_concept_predictNet.parameters())
        + list(resource_dependency_predictNet.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay)
    criterion = nn.BCELoss()

    print("Training!!!!")
    best_val_auc = 0
    # v50: resume from the per-epoch state file if one exists
    import random, os, json as _json
    state_path = f"{args.out_dir}/state_{args.tag}.pt"; start_epoch = 0; t_start = time.time()
    nets = {'gat': gat, 'siamesenet': siamesenet, 'rc': resource_concept_predictNet, 'rd': resource_dependency_predictNet}
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=device, weights_only=False)
        for k, m in nets.items(): m.load_state_dict(st[k])
        optimizer.load_state_dict(st['optimizer']); best_val_auc = st['best_val_auc']; start_epoch = st['epoch'] + 1
        np.random.set_state(st['np_rng']); random.setstate(st['py_rng']); torch.set_rng_state(st['torch_rng'].cpu())  # v54: RNG states must be CPU ByteTensors (map_location moves them to the GPU)
        if torch.cuda.is_available() and st.get('cuda_rng') is not None: [torch.cuda.set_rng_state(s.cpu(), i) for i, s in enumerate(st['cuda_rng'][:torch.cuda.device_count()])]  # v54: a state saved on two GPUs resumes on one
        print(f"Resumed from {state_path}: next epoch {start_epoch}, best val AUC {best_val_auc:.4f}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        epoch_start_time = time.time()

        X_train = np.array(shuffle(train_data, random_state=args.seed))
        total_loss = 0
        gat.train()
        siamesenet.train()
        resource_concept_predictNet.train()
        resource_dependency_predictNet.train()

        batch_idx = 0
        for i in range(X_train.shape[0] // args.batch_size):
            x = X_train[batch_idx * args.batch_size: batch_idx * args.batch_size + args.batch_size]
            batch_idx += 1
            c1, c2 = x[:, 0], x[:, 1]
            target = x[:, -1]

            optimizer.zero_grad()
            gat_output = gat(homogeneous_data.x.float(), homogeneous_data.edge_index)

            # Calculate main loss
            target = torch.tensor(target).to(device)
            preq_pred_prob = siamesenet(gat_output[c1], gat_output[c2])
            loss1 = criterion(preq_pred_prob, target[:, None].float())

            # Calculate auxiliary loss related to resource-concept containment
            r_contain_c_data = r_contain_c_train[r_contain_c_train['concept'].isin(c1.tolist() + c2.tolist())]
            if len(r_contain_c_data) > args.batch_size:
                r_contain_c_data = r_contain_c_data.sample(n=args.batch_size, random_state=args.seed)

            resources_for_aux1 = []

            if not r_contain_c_data.empty:
                resource, concept, result = zip(*r_contain_c_data.itertuples(index=False, name=None))
                resources_for_aux1.extend(resource)

                adjusted_resource_indices = [r + num_concepts for r in resource]
                concept_indices = [c for c in concept]
                result = [s for s in result]
                result = torch.tensor(result).to(device)
                resource_concept_output = resource_concept_predictNet(gat_output[adjusted_resource_indices],
                                                                      gat_output[concept_indices])
                loss2 = criterion(resource_concept_output, result[:, None].float())
            else:
                loss2 = torch.tensor(0.0, requires_grad=True).to(device)

            # Calculate auxiliary loss related to resource-resource dependency
            if resources_for_aux1:
                r_depend_on_r_data = r_depend_on_r_train[
                    r_depend_on_r_train['resource_1'].isin(resources_for_aux1)
                    | r_depend_on_r_train['resource_2'].isin(resources_for_aux1)]
                if len(r_depend_on_r_data) > args.batch_size:
                    r_depend_on_r_data = r_depend_on_r_data.sample(n=args.batch_size, random_state=args.seed)

                if not r_depend_on_r_data.empty:
                    resource1, resource2, result = zip(*r_depend_on_r_data.itertuples(index=False, name=None))
                    adjusted_resource1_indices = [r + num_concepts for r in resource1]
                    adjusted_resource2_indices = [r + num_concepts for r in resource2]
                    result = [s for s in result]
                    result = torch.tensor(result).to(device)
                    resource_dependency_output = resource_dependency_predictNet(gat_output[adjusted_resource1_indices],
                                                                                gat_output[adjusted_resource2_indices])
                    loss3 = criterion(resource_dependency_output, result[:, None].float())
                else:
                    loss3 = torch.tensor(0.0, requires_grad=True).to(device)
            else:
                loss3 = torch.tensor(0.0, requires_grad=True).to(device)

            # Total loss
            loss = loss1 + args.alpha * loss2 + args.beta * loss3
            total_loss += loss
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(gat.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(siamesenet.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(resource_concept_predictNet.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(resource_dependency_predictNet.parameters(), max_norm=1.0)

            optimizer.step()

        average_loss = (total_loss / X_train.shape[0]).float()
        print("epoch: {}, average loss: {}".format(epoch, average_loss.item()))

        # Evaluate on the validation data
        val_metrics = evaluate(args, gat, siamesenet, resource_concept_predictNet, resource_dependency_predictNet,
                               homogeneous_data, val_data, r_contain_c_val, r_depend_on_r_val, num_concepts, device)
        print(f'Validation metrics (Concept Prerequisite Relation): {val_metrics["main_task"]}')
        print(f'Validation metrics (Document-Concept Containment Relation): {val_metrics["resource_concept"]}')
        print(f'Validation metrics (Document-Document Dependency Relation): {val_metrics["resource_dependency"]}')

        # Save model
        if val_metrics['main_task']['AUC'] > best_val_auc:
            best_val_auc = val_metrics['main_task']['AUC']
            model_name = f"{args.out_dir}/GKROM_{args.tag}.pth"
            torch.save({
                'gat_state_dict': gat.state_dict(),
                'siamesenet_state_dict': siamesenet.state_dict(),
                'resource_concept_predictNet_state_dict': resource_concept_predictNet.state_dict(),
                'resource_dependency_predictNet_state_dict': resource_dependency_predictNet.state_dict(),
            }, model_name)
            print(f'Saved new best model with val_auc: {best_val_auc:.4f}')
            print(f"Model parameters saved to {model_name}！")

        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        print(f'Epoch {epoch} duration: {epoch_duration:.2f} seconds\n')
        # v50: save the full training state after every epoch (written to a temp file, then renamed)
        st = {k: m.state_dict() for k, m in nets.items()}
        st.update(optimizer=optimizer.state_dict(), epoch=epoch, best_val_auc=best_val_auc, np_rng=np.random.get_state(),
                  py_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        torch.save(st, state_path + '.tmp'); os.replace(state_path + '.tmp', state_path)
        open(f"{args.out_dir}/progress_{args.tag}.jsonl", "a").write(_json.dumps({"epoch": epoch, "val_auc": float(val_metrics['main_task']['AUC']), "best_val_auc": float(best_val_auc), "utc": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}) + "\n")
        if (time.time() - t_start) / 3600 > args.max_hours and epoch < args.epochs - 1:
            print(f"STOPPED after epoch {epoch} (wall-time limit); rerun the same command with this out_dir to resume. No test score was computed.", flush=True)
            return


    # v45: evaluate the best-validation model on the test file and write per-pair predictions
    import os, json
    from sklearn.metrics import roc_auc_score
    ck = torch.load(f"{args.out_dir}/GKROM_{args.tag}.pth", map_location=device, weights_only=False)
    gat.load_state_dict(ck['gat_state_dict']); siamesenet.load_state_dict(ck['siamesenet_state_dict'])
    gat.eval(); siamesenet.eval()
    test_df = pd.read_csv(f"{args.split_dir}/depend_on_c_data_test.csv", header=0)
    with torch.no_grad():
        out = gat(homogeneous_data.x.float(), homogeneous_data.edge_index)
        c1 = torch.tensor(test_df.iloc[:, 0].to_numpy()); c2 = torch.tensor(test_df.iloc[:, 1].to_numpy())
        p = siamesenet(out[c1], out[c2]).cpu().numpy().ravel()
    test_df.assign(p=p).to_csv(f"{args.out_dir}/pred_{args.tag}.csv", index=False)
    res = {"tag": args.tag, "best_val_auc": float(best_val_auc), "test_auc": float(roc_auc_score(test_df.iloc[:, 2], p)), "epochs": args.epochs}
    print("RESULT " + json.dumps(res), flush=True)
    open(f"{args.out_dir}/results.jsonl", "a").write(json.dumps(res) + "\n")


if __name__ == '__main__':
    start_time = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    train(args)
    end_time = time.time()
    total_time = end_time - start_time
    print(f'Train time: {total_time:.2f} seconds\n')
    # train_time: 20504.34s
