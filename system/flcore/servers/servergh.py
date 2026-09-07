import time
import copy
import torch
import torch.nn as nn
from flcore.clients.clientgh import clientGH
from flcore.servers.serverbase import Server
from threading import Thread
from torch.utils.data import DataLoader


class FedGH(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.global_model = None

        # select slow clients
        self.set_slow_clients()
        self.set_clients(clientGH)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        # self.load_model()
        self.Budget = []
        self.CEloss = nn.CrossEntropyLoss()
        self.server_learning_rate = args.server_learning_rate

        self.head = copy.deepcopy(self.clients[0].model.head)
        self.opt_h = torch.optim.SGD(self.head.parameters(), lr=self.server_learning_rate)


    def train(self):
        if self.paper_protocol:
            return self.train_paper_protocol()
        for i in range(self.global_rounds+1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.send_models()

            if i%self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate personalized models")
                self.evaluate()

            for client in self.selected_clients:
                client.train()
                client.collect_protos()

            # threads = [Thread(target=client.train)
            #            for client in self.selected_clients]
            # [t.start() for t in threads]
            # [t.join() for t in threads]

            self.receive_protos()
            self.train_head()

            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        # self.print_(max(self.rs_test_acc), max(
        #     self.rs_train_acc), min(self.rs_train_loss))
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:])/len(self.Budget[1:]))

        self.save_results()

    def paper_extra_checkpoint_state(self):
        return {"head": copy.deepcopy(self.head.state_dict())}

    def paper_load_extra_checkpoint_state(self, state):
        self.head.load_state_dict(state["head"])
        for client in self.clients:
            client.set_parameters(self.head)

    def train_paper_protocol(self):
        self.send_models()
        self.paper_evaluate_validation(0, allow_checkpoint=False)
        for round_idx in range(1, self.global_rounds + 1):
            start = time.time()
            self.selected_clients = self.select_clients()
            for client in self.selected_clients:
                client.set_parameters(self.head)
                client.train()
                client.collect_protos()
            self.receive_protos()
            uplink_bytes = sum(
                self.paper_prototype_payload_bytes(client.protos)
                for client in self.selected_clients
            )
            head_bytes = self.paper_model_bytes(self.head)
            self.train_head()
            self.paper_record_communication(
                uplink_bytes=uplink_bytes,
                downlink_bytes=head_bytes * len(self.selected_clients),
            )
            self.Budget.append(time.time() - start)
            if round_idx % self.eval_gap == 0 or round_idx == self.global_rounds:
                self.send_models()
                print(f"\n-------------Round number: {round_idx}-------------")
                self.paper_evaluate_validation(round_idx)
        self.paper_finalize()


    def send_models(self):
        assert (len(self.clients) > 0)

        for client in self.clients:
            start_time = time.time()
            
            client.set_parameters(self.head)

            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_protos(self):
        assert (len(self.selected_clients) > 0)

        self.uploaded_ids = []
        self.uploaded_protos = []
        for client in self.selected_clients:
            self.uploaded_ids.append(client.id)
            for cc in client.protos.keys():
                y = torch.tensor(cc, dtype=torch.int64, device=self.device)
                self.uploaded_protos.append((client.protos[cc], y))
            
    def train_head(self):
        proto_loader = DataLoader(self.uploaded_protos, self.batch_size, drop_last=False, shuffle=True)

        for p, y in proto_loader:
            out = self.head(p)
            loss = self.CEloss(out, y)
            self.opt_h.zero_grad()
            loss.backward()
            self.opt_h.step()
