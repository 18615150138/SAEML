import csv
import random
import time
from collections import deque
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from data import Scene, PIE, COIL100, MSRCV, Webkb, sources
from model_SAEML import SAEML,get_loss_fisher
from metrics import confidence, name2abbrv
np.set_printoptions(precision=4, suppress=True)

print(torch.__version__)
print(torch.cuda.is_available())

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

def normal1(args,A,B,fisher_c,ulossweight):

    if args.DatasetName == 'PIE':
        dataset = PIE()
    elif args.DatasetName == 'Scene':
        dataset = Scene()
    elif args.DatasetName == 'sources':
        dataset = sources()
    elif args.DatasetName == 'Webkb':
        dataset = Webkb()
    elif args.DatasetName == 'COIL100':
        dataset = COIL100()
    elif args.DatasetName == 'MSRCV':
        dataset = MSRCV()
    else:
        print('Dataset not recognized.')


    num_samples = len(dataset)
    num_classes = dataset.num_classes
    num_views = dataset.num_views
    dims = dataset.dims
    index = np.arange(num_samples)
    np.random.shuffle(index)
    train_index, test_index = index[:int(0.8 * num_samples)], index[int(0.8 * num_samples):]

    # 加上冲突再进行实验
    #dataset.postprocessing(test_index, addNoise=True, sigma=0.5, ratio_noise=0.1, addConflict=True, ratio_conflict=0.4)

    train_loader = DataLoader(Subset(dataset, train_index), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(Subset(dataset, test_index), batch_size=args.batch_size, shuffle=False)

    model = SAEML(num_views, dims, num_classes)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)


    train_losses = []
    test_losses = []
    metrics_max = {}
    acc_max = 0
    acc_max_epoch = 0


    # Early stopp
    patience = 3
    delta = 0.01
    acc_history = deque(maxlen=patience + 1)


    for epoch in range(1, args.epochs + 1):

        train_loss_epoch = 0
        test_loss_epoch = 0
        num_correct_train, num_sample_train = 0, 0
        num_correct_test, num_sample_test = 0, 0
        for phase in ["train", "test"]:
            if phase == "train":
                evas = []
                Ys = []
                model.train()
                for X, Y, indexes in train_loader:
                    for v in range(num_views):
                        X[v] = X[v].to(device)
                    Y = Y.to(device)

                    evidences, evidence_a, u_category = model(X)

                    _, Y_pre = torch.max(evidence_a, dim=1)
                    evas.append(evidence_a.cpu().detach().numpy())
                    Ys.append(Y.cpu().detach().numpy())
                    num_correct_train += (Y_pre == Y).sum().item()
                    num_sample_train += Y.shape[0]

                    train_loss = get_loss_fisher(evidences, evidence_a, Y, epoch, u_category, A, B, fisher_c, ulossweight)

                    optimizer.zero_grad()
                    train_loss.backward()
                    optimizer.step()
                    train_loss_epoch += train_loss.item() * Y.shape[0]
                acc_train = num_correct_train / num_sample_train
                print('====> acc_train: {:.4f}'.format(acc_train))
            elif phase == "test":
                model.eval()
                Y_all, model_pred_all = [], []
                for X, Y, indexes in test_loader:
                    for v in range(num_views):
                        X[v] = X[v].to(device)
                    Y = Y.to(device)
                    Y_all.append(Y)

                    with torch.no_grad():
                        evidences, evidence_a, u_category = model(X)
                        evi_alp = evidence_a + 1
                        model_pred_all.append(evi_alp.to(device))

                        _, Y_pre = torch.max(evidence_a, dim=1)
                        num_correct_test += (Y_pre == Y).sum().item()
                        num_sample_test += Y.shape[0]

                        test_loss = get_loss_fisher(evidences, evidence_a, Y, epoch, u_category, A, B, fisher_c,ulossweight)

                        test_loss_epoch += test_loss.item() * Y.shape[0]

                Y_all = torch.cat(Y_all, dim=0)
                model_pred_all = torch.cat(model_pred_all, dim=0)
                acc_test = num_correct_test / num_sample_test
                print('====> acc_test: {:.4f}'.format(acc_test))
                acc_history.append(acc_test)

                if len(acc_history) > patience:
                    should_stop = True
                    for i in range(1, patience + 1):
                        if abs(acc_history[-i] - acc_history[-i - 1]) >= delta:
                            should_stop = False
                            break
                    if should_stop and acc_test >= acc_max:
                        acc_max = acc_test
                        acc_max_epoch = epoch
                        metrics = {}
                        scores = {}
                        for name in ['max_prob', 'max_alpha', 'alpha0']:
                            aupr, auroc, score = confidence(Y=Y_all, alpha=model_pred_all, uncertainty_type=name,return_scores=True)
                            abb_name = name2abbrv[name]
                            metrics[f'id_{abb_name}_apr'], metrics[f'id_{abb_name}_auroc'] = aupr, auroc
                            scores[f'{abb_name}'] = score
                        metrics_max = metrics
                        scores_max = scores

        train_losses.append(train_loss_epoch / num_sample_train)
        test_losses.append(test_loss_epoch / num_sample_test)

    # #在所有epoch结束之后绘制train_loss,test_loss曲线图
    # plt.figure(figsize=(12, 6))
    # plt.plot(range(1, args.epochs + 1), train_losses, label='Train Loss', color='blue')
    # plt.plot(range(1, args.epochs + 1), test_losses, label='Test Loss', color='red')
    # plt.xlabel('Epoch')
    # plt.ylabel('Loss')
    # plt.title('Train and Test Loss over Epochs')
    # plt.legend()
    # plt.grid(True)
    # plt.show()

    return acc_max,metrics_max['id_max_alpha_apr'],metrics_max['id_max_alpha_auroc'],metrics_max['id_alpha0_apr'],metrics_max['id_alpha0_auroc'],metrics_max['id_max_prob_apr'],metrics_max['id_max_prob_auroc']

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=100, metavar='N',
                        help='input batch size for training [default: 100]')
    parser.add_argument('--epochs', type=int, default=300, metavar='N',
                        help='number of epochs to train [default: 500]')
    parser.add_argument('--annealing_step', type=int, default=50, metavar='N',
                        help='gradually increase the value of lambda from 0 to 1')
    parser.add_argument('--lr', type=float, default=0.008, metavar='LR',
                        help='learning rate')
    parser.add_argument('--DatasetName', type=str, default='Scene', metavar='N',
                        help='PIE/Scene/sources/Webkb/COIL100/MSRCV')
    args = parser.parse_args()
    seeds = [5555, 77, 8675, 9999, 10101]

    result_file_path = f'SAMEL_results/Ours_normal_result/{args.DatasetName}_2ed.csv'
    with open(result_file_path, mode='a', newline='') as file:
        writer = csv.writer(file)
        param_header = ['Parameter', 'Value']
        writer.writerow(param_header)
        param_rows = [
            ['batch_size', args.batch_size],
            ['epochs', args.epochs],
            ['annealing_step', args.annealing_step],
            ['lr', args.lr],
            ['DatasetName', args.DatasetName]
        ]
        writer.writerows(param_rows)
        writer.writerow([])
        header = ['A']+['B']+['fisher_c']+['ulossweight'] + \
                 [f'acc{i + 1}' for i in range(5)] + ['acc_mean', 'acc_var', 'acc_std'] + \
                 [f'max_alpha_apr{i + 1}' for i in range(5)] + ['max_alpha_apr_mean', 'max_alpha_apr_var','max_alpha_apr_std'] + \
                 [f'max_alpha_auroc{i + 1}' for i in range(5)] + ['max_alpha_auroc_mean', 'max_alpha_auroc_var','max_alpha_auroc_std'] + \
                 [f'alpha0_apr{i + 1}' for i in range(5)] + ['alpha0_apr_mean', 'alpha0_apr_var', 'alpha0_apr_std'] + \
                 [f'alpha0_auroc{i + 1}' for i in range(5)] + ['alpha0_auroc_mean', 'alpha0_auroc_var','alpha0_auroc_std'] + \
                 [f'P_apr{i + 1}' for i in range(5)] + ['P_apr_mean', 'P_apr_var', 'P_apr_std'] + \
                 [f'P_auroc{i + 1}' for i in range(5)] + ['P_auroc_mean', 'P_auroc_var', 'P_auroc_std']
        writer.writerow(header)
        file.flush()

        for A in [1]:
            for B in [3]:  # 1
                for fisher_c in [0.005]:  # 0.005
                    for ulossweight in [0.04]:  # 0.5
                        best_accs = []
                        max_alpha_aprs = []
                        max_alpha_aurocs = []
                        alpha0_aprs = []
                        alpha0_aurocs = []
                        P_aprs = []
                        P_aurocs = []
                        start_time0 = time.time()
                        for i in range(5):
                            seed=seeds[i]
                            set_seed(seed)
                            start_time = time.time()

                            best_acc, max_alpha_apr, max_alpha_auroc, alpha0_apr, alpha0_auroc, P_apr, P_auroc = normal1(args,A, B, fisher_c, ulossweight)

                            best_accs.append([best_acc])
                            max_alpha_aprs.append([max_alpha_apr])
                            max_alpha_aurocs.append([max_alpha_auroc])
                            alpha0_aprs.append([alpha0_apr])
                            alpha0_aurocs.append([alpha0_auroc])
                            P_aprs.append([P_apr])
                            P_aurocs.append([P_auroc])

                            end_time = time.time()
                            elapsed_time = end_time - start_time
                            print("运行时间：", elapsed_time, "秒", " acc: ", best_acc)

                        best_accs_aver = np.mean(best_accs)
                        best_accs_var = np.var(best_accs)
                        best_accs_stdv = np.std(best_accs)
                        best_accs.append([best_accs_aver])
                        best_accs.append([best_accs_var])
                        best_accs.append([best_accs_stdv])

                        max_alpha_aprs_aver = np.mean(max_alpha_aprs)
                        max_alpha_aprs_var = np.var(max_alpha_aprs)
                        max_alpha_aprs_stdv = np.std(max_alpha_aprs)
                        max_alpha_aprs.append([max_alpha_aprs_aver])
                        max_alpha_aprs.append([max_alpha_aprs_var])
                        max_alpha_aprs.append([max_alpha_aprs_stdv])

                        max_alpha_aurocs_aver = np.mean(max_alpha_aurocs)
                        max_alpha_aurocs_var = np.var(max_alpha_aurocs)
                        max_alpha_aurocs_stdv = np.std(max_alpha_aurocs)
                        max_alpha_aurocs.append([max_alpha_aurocs_aver])
                        max_alpha_aurocs.append([max_alpha_aurocs_var])
                        max_alpha_aurocs.append([max_alpha_aurocs_stdv])

                        alpha0_aprs_aver = np.mean(alpha0_aprs)
                        alpha0_aprs_var = np.var(alpha0_aprs)
                        alpha0_aprs_stdv = np.std(alpha0_aprs)
                        alpha0_aprs.append([alpha0_aprs_aver])
                        alpha0_aprs.append([alpha0_aprs_var])
                        alpha0_aprs.append([alpha0_aprs_stdv])

                        alpha0_aurocs_aver = np.mean(alpha0_aurocs)
                        alpha0_aurocs_var = np.var(alpha0_aurocs)
                        alpha0_aurocs_stdv = np.std(alpha0_aurocs)
                        alpha0_aurocs.append([alpha0_aurocs_aver])
                        alpha0_aurocs.append([alpha0_aurocs_var])
                        alpha0_aurocs.append([alpha0_aurocs_stdv])

                        P_aprs_aver = np.mean(P_aprs)
                        P_aprs_var = np.var(P_aprs)
                        P_aprs_stdv = np.std(P_aprs)
                        P_aprs.append([P_aprs_aver])
                        P_aprs.append([P_aprs_var])
                        P_aprs.append([P_aprs_stdv])

                        P_aurocs_aver = np.mean(P_aurocs)
                        P_aurocs_var = np.var(P_aurocs)
                        P_aurocs_stdv = np.std(P_aurocs)
                        P_aurocs.append([P_aurocs_aver])
                        P_aurocs.append([P_aurocs_var])
                        P_aurocs.append([P_aurocs_stdv])

                        flat_best_accs = [item for sublist in best_accs for item in sublist]
                        flat_max_alpha_aprs = [item for sublist in max_alpha_aprs for item in sublist]
                        flat_max_alpha_aurocs = [item for sublist in max_alpha_aurocs for item in sublist]
                        flat_alpha0_aprs = [item for sublist in alpha0_aprs for item in sublist]
                        flat_alpha0_aurocs = [item for sublist in alpha0_aurocs for item in sublist]
                        flat_P_aprs = [item for sublist in P_aprs for item in sublist]
                        flat_P_aurocs = [item for sublist in P_aurocs for item in sublist]

                        writer.writerow(
                            [A]+[B]+[fisher_c]+[ulossweight]+flat_best_accs + flat_max_alpha_aprs + flat_max_alpha_aurocs + flat_alpha0_aprs + flat_alpha0_aurocs + flat_P_aprs + flat_P_aurocs)
                        file.flush()
                        end_time0 = time.time()
                        elapsed_time0 = end_time0 - start_time0
                        print("运行时间：", elapsed_time0, "秒", '   best_acc:', best_accs)