from collections import defaultdict


class Components:
    def __init__(self, keys):
        self.parent = {key: key for key in keys}
        self.size = {key: 1 for key in keys}

    def root(self, key):
        parent = self.parent
        head = key
        while parent[head] != head:
            head = parent[head]
        while parent[key] != key:
            successor = parent[key]
            parent[key] = head
            key = successor
        return head

    def union(self, left, right):
        a, b = self.root(left), self.root(right)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]

    def partition(self):
        current = defaultdict(list)
        for key in sorted(self.parent):
            current[self.root(key)].append(key)
        names = sorted(current.values())
        return {entry[0]: tuple(entry) for entry in names}
