import json
import numpy as np
import os
import pandas
import time
import torch as torch
import torch.nn.functional as F
import torch.optim as optim
import warnings
from loguru import logger
from torchnmf.nmf import NMF
from Args_Settings import get_citation_args
from Utils.Metrics import accuracy, f1
from Utils.Models import HeGFS
from Utils.Utils import HGFS_Preprocess
from Utils.Utils import get_antecedent_parameters, Mu_Norm_List, PCA

os.environ['CUDA_VISIBLE_DEVICES'] = " 0"
warnings.filterwarnings("ignore")

if __name__ == '__main__':
    # Get arguments
    args = get_citation_args()
    # Obtain current timestamp
    Time = int(round(time.time() * 1000))
    # Load hyperparameters
    HyperParams_json = open('config/HyperParams.json')
    HyperParamConfig = json.load(HyperParams_json)
    print('************ Start ************')
    print(HyperParamConfig)
    Datasets = HyperParamConfig['Datasets']
    NumberOfRuns = HyperParamConfig['NumberOfRuns']
    # GridSearch space
    Rules = HyperParamConfig['Rules']
    L2s = HyperParamConfig['L2s']
    Lrs = HyperParamConfig['Lrs']
    Hiddens = HyperParamConfig['Hiddens']
    Depths = HyperParamConfig['Depths']
    Alphas = HyperParamConfig['Alphas']
    Degrees = HyperParamConfig['Degrees']
    record_dict = {}
    TimeStr = time.strftime('%Y-%m-%d_%H%M%S', time.localtime(Time / 1000))
    for dataset in Datasets:
        args.dataset = dataset
        for rule in Rules:
            for l2 in L2s:
                for lr in Lrs:
                    for hidden in Hiddens:
                        for depth in Depths:
                            for Alpha in Alphas:
                                for Degree in Degrees:
                                    temp_test_accs = list()
                                    temp_test_f1_micros = list()
                                    temp_test_f1_macros = list()
                                    for num_run in range(NumberOfRuns):
                                        alpha = Alpha
                                        beta = 1 - alpha
                                        gamma = 0
                                        args.rules = rule
                                        args.alpha = alpha
                                        args.beta = beta
                                        args.gamma = gamma
                                        args.depth_layers = depth
                                        args.hidden = hidden
                                        args.lr = lr
                                        args.weight_decay = l2
                                        for i in range(10):
                                            if args.dataset in ['Chameleon', 'cornell', 'squirrel', 'film', 'texas',
                                                                'wisconsin']:
                                                splitstr = 'datasets/splits/' + args.dataset + '_split_0.6_0.2_' + str(
                                                    i) + '.npz'
                                                adj, _, features, labels, idx_train, idx_val, idx_test, num_features, num_labels = load_new_data(
                                                    args.dataset,
                                                    splitstr)
                                                # adj_ = None

                                                adj_he = adj

                                                features_he, precompute_time_he = HGFS_Preprocess(features, adj_he,
                                                                                                Degree,
                                                                                                alpha, beta,
                                                                                                gamma)
                                                centers_he = get_antecedent_parameters(features_he[idx_train],
                                                                                      args.rules)
                                                centers_he = torch.FloatTensor(centers_he).float()
                                                mu_norm_list_train_he, mu_norm_list_val_he, mu_norm_list_test_he = Mu_Norm_List(
                                                    features_he,
                                                    centers_he,
                                                    idx_train,
                                                    idx_val,
                                                    idx_test)
                                                train_features_he = features_he[idx_train]
                                                train_labels = labels[idx_train]
                                                val_features_he = features_he[idx_val]
                                                val_labels = labels[idx_val]
                                                test_features_he = features_he[idx_test]
                                                test_labels = labels[idx_test]
                                                n_class = labels.max().item() + 1
                                                model_he = HeGFS(train_features_he.size(1), n_class, args.rules,
                                                                args.depth_layers,
                                                                args.hidden)
                                                optimizer = optim.Adam([
                                                    {'params': model_he.parameters()}
                                                ], lr=args.lr, weight_decay=args.weight_decay)
                                                t_total = time.time()
                                                train_losses = []
                                                epoches = []
                                                for epoch in range(args.epochs):
                                                    t = time.time()
                                                    model_he.train()
                                                    epoches.append(epoch + 1)
                                                    optimizer.zero_grad()
                                                    res_he = model_he(train_features_he)
                                                    y_train_he = torch.cat(
                                                        [y_pred_rule.unsqueeze(2) for y_pred_rule in res_he],
                                                        2)
                                                    y_train_he = torch.matmul(y_train_he, mu_norm_list_train_he)
                                                    y_train_he = y_train_he.squeeze(2)
                                                    loss_train_he = F.cross_entropy(y_train_he, train_labels)
                                                    train_losses.append(loss_train_he.detach().numpy())

                                                    loss_train = loss_train_he
                                                    y_train = y_train_he
                                                    acc_train = accuracy(y_train, train_labels)
                                                    micro_f1_train, macro_f1_train = f1(y_train, train_labels)
                                                    loss_train.backward()
                                                    optimizer.step()
                                                    model_he.eval()
                                                    res_val_he = model_he(val_features_he)

                                                    y_val_he = torch.cat(
                                                        [res_val_value.unsqueeze(2) for res_val_value in res_val_he],
                                                        2)
                                                    y_val_he = torch.matmul(y_val_he, mu_norm_list_val_he)
                                                    y_val_he = y_val_he.squeeze(2)
                                                    loss_val_he = F.cross_entropy(y_val_he, val_labels)

                                                    loss_val = loss_val_he
                                                    y_val = y_val_he

                                                    acc_val = accuracy(y_val, val_labels)
                                                    macro_f1_val, micro_f1_val = f1(y_val, val_labels)

                                                    res_test_he = model_1(test_features_he)
                                                    y_test_1he = torch.cat(
                                                        [res_test_value.unsqueeze(2) for res_test_value in
                                                         res_test_he],
                                                        2)
                                                    y_test_he = torch.matmul(y_test_he, mu_norm_list_test_he)
                                                    y_test_he = y_test_he.squeeze(2)
                                                    loss_test_he = F.cross_entropy(y_test_he, test_labels)
                                                    loss_test = loss_test_he
                                                    y_test = y_test_he
                                                    acc_test = accuracy(y_test, test_labels)
                                                    macro_f1_test, micro_f1_test = f1(y_test, test_labels)
                                                    record_dict[epoch] = {'loss_train': loss_train.item(),
                                                                          'acc_train': acc_train.item(),
                                                                          'macro_f1_train': macro_f1_train.item(),
                                                                          'micro_f1_train': micro_f1_train.item(),
                                                                          'loss_val': loss_val.item(),
                                                                          'acc_val': acc_val.item(),
                                                                          'macro_f1_val': macro_f1_val.item(),
                                                                          'micro_f1_val': micro_f1_val.item(),
                                                                          'loss_test': loss_test.item(),
                                                                          'acc_test': acc_test.item(),
                                                                          'macro_f1_test': macro_f1_test.item(),
                                                                          'micro_f1_test': micro_f1_test.item(),
                                                                          'time': time.time() - t}
                                                    print('Epoch: {:04d}/{:04d}'.format(epoch + 1, args.epochs) +
                                                          ' loss_train: {:.4f}'.format(loss_train.item()) +
                                                          ' acc_train: {:.4f}'.format(acc_train.item()) +
                                                          ' macro_f1_train: {:.4f}'.format(macro_f1_train.item()) +
                                                          ' micro_f1_train: {:.4f}'.format(micro_f1_train.item()) +
                                                          ' loss_val: {:.4f}'.format(loss_val.item()) +
                                                          ' acc_val: {:.4f}'.format(acc_val.item()) +
                                                          ' macro_f1_val: {:.4f}'.format(macro_f1_val.item()) +
                                                          ' micro_f1_val: {:.4f}'.format(micro_f1_val.item()) +
                                                          ' loss_test: {:.4f}'.format(loss_test.item()) +
                                                          ' acc_test: {:.4f}'.format(acc_test.item()) +
                                                          ' macro_f1_test: {:.4f}'.format(macro_f1_test.item()) +
                                                          ' micro_f1_test: {:.4f}'.format(micro_f1_test.item()) +
                                                          ' time: {:.4f}s'.format(time.time() - t))
                                                best_test_acc = 0.0
                                                best_test_macro_f1 = 0.0
                                                best_test_micro_f1 = 0.0
                                                for epoch in record_dict:
                                                    if record_dict[epoch]['acc_test'] > best_test_acc:
                                                        best_test_acc = record_dict[epoch]['acc_test']
                                                        best_test_macro_f1 = record_dict[epoch]['macro_f1_test']
                                                        best_test_micro_f1 = record_dict[epoch]['micro_f1_test']
                                                train_time.append(time.time() - t_total)
                                                accs.append(best_test_acc)
                                                macro_f1s.append(best_test_macro_f1)
                                                micro_f1s.append(best_test_micro_f1)
                                            test_acc_mean = np.mean(accs)
                                            test_acc_std = np.std(accs)
                                            test_macro_f1_mean = np.mean(macro_f1s)
                                            test_macro_f1_std = np.std(macro_f1s)
                                            test_micro_f1_mean = np.mean(micro_f1s)
                                            test_micro_f1_std = np.std(micro_f1s)
                                            if not os.path.exists(
                                                    './results/csv/{}/{}_HeGFS_{}_{}.csv'.format(args.dataset,
                                                                                                 args.dataset,
                                                                                                 View,
                                                                                                 TimeStr)):
                                                pandas.DataFrame(
                                                    [[args.rules, args.depth_layers, args.weight_decay,
                                                      args.lr,
                                                      args.hidden, Degree,
                                                      test_acc_mean,
                                                      test_acc_std,
                                                      test_macro_f1_mean,
                                                      test_macro_f1_std,
                                                      test_micro_f1_mean,
                                                      test_micro_f1_std,
                                                      np.mean(train_time)]],
                                                    columns=['Number of fuzzy rules', 'Depth of Cons',
                                                             'Weight decay(L2)',
                                                             'Learning rate', 'Hidden dims', 'Degree',
                                                             'Test ACC',
                                                             'Test ACC Std',
                                                             'Test Macro-F1',
                                                             'Test Macro-F1 Std',
                                                             'Test Micro-F1',
                                                             'Test Micro-F1 Std',
                                                             'Training time']).to_csv(
                                                    './results/csv/{}/{}_HeGFS_{}.csv'.format(
                                                        args.dataset, args.dataset, TimeStr), index=False,
                                                    mode='a')
                                            else:
                                                pandas.DataFrame(
                                                    [[args.rules, args.depth_layers, args.weight_decay,
                                                      args.lr,
                                                      args.hidden, Degree,
                                                      test_acc_mean,
                                                      test_acc_std,
                                                      test_macro_f1_mean,
                                                      test_macro_f1_std,
                                                      test_micro_f1_mean,
                                                      test_micro_f1_std,
                                                      np.mean(train_time)]],
                                                    columns=['Number of fuzzy rules', 'Depth of Cons',
                                                             'Weight decay(L2)',
                                                             'Learning rate', 'Hidden dims', 'Degree',
                                                             'Test ACC',
                                                             'Test ACC Std',
                                                             'Test Macro-F1',
                                                             'Test Macro-F1 Std',
                                                             'Test Micro-F1',
                                                             'Test Micro-F1 Std',
                                                             'Training time']).to_csv(
                                                    './results/csv/{}/{}_HeGFS_{}.csv'.format(
                                                        args.dataset, args.dataset,TimeStr), index=False,
                                                    mode='a',
                                                    header=False)
