from concurrent.futures import CancelledError, Future
from multiprocessing import Pipe
from queue import Queue
from threading import Event, Thread

import pytest
from psutil import NoSuchProcess

from orcflow.handle import ResultProxy, Run
from orcflow.node import Node, NodeType
from orcflow.scheduler import Scheduler
from orcflow.serialization import serialize_call
from orcflow.types import Request, Status


class FakeManager:
    def Queue(self):
        return Queue()


class FakePool:
    def __init__(self):
        self.calls = []
        self.futures = []

    def schedule(self, fn, args=(), timeout=None):
        future = Future()
        self.calls.append((fn, args, timeout))
        self.futures.append(future)
        return future


class FakeThread:
    def __init__(self):
        self.joins = 0

    def join(self):
        self.joins += 1


class FakeRuntime:
    def __init__(self, concurrency=None):
        self.id = "test-runtime"
        self.verbose = False
        self.manager = FakeManager()
        self.concurrency = concurrency or {}
        self.nodes = {}
        self.registry = {}
        self.pool = FakePool()


def make_scheduler(concurrency=None):
    runtime = FakeRuntime(concurrency)
    scheduler = Scheduler(runtime)
    runtime.scheduler = scheduler
    return scheduler, runtime


def dummy():
    return None


@pytest.mark.parametrize("submission_path", ["direct", "worker_request"])
def test_tree_snapshot_waits_for_child_registration(monkeypatch, submission_path):
    scheduler, runtime = make_scheduler()
    root = Node("root", NodeType.FLOW)
    run = Run(scheduler.submit(dummy, node=root), runtime, root)
    child_added = Event()
    release = Event()
    snapshot_started = Event()
    snapshot_ready = Event()
    snapshots = []
    original_add = Node.add

    def pause_after_add(self, *args, **kwargs):
        node = original_add(self, *args, **kwargs)
        child_added.set()
        if not release.wait(5):
            raise TimeoutError("Child registration was not released")
        return node

    monkeypatch.setattr(Node, "add", pause_after_add)

    receiver = sender = None
    if submission_path == "direct":
        producer = Thread(target=lambda: scheduler.submit(dummy, parent=root.id, name="child"))
    else:
        receiver, sender = Pipe(duplex=False)
        scheduler.requests.put((
            Request.SUBMIT, serialize_call(dummy, (), {}), "child-id", root.id,
            "child", None, None, sender,
        ))
        scheduler.requests.put((Request.STOP,))
        producer = Thread(target=scheduler._run)

    def take_snapshot():
        snapshot_started.set()
        snapshots.append(run.tree())
        snapshot_ready.set()

    reader = Thread(target=take_snapshot)
    producer.start()
    try:
        assert child_added.wait(5)
        reader.start()
        assert snapshot_started.wait(5)
        assert not snapshot_ready.wait(0.1), "Snapshot exposed an unregistered child"
    finally:
        release.set()
        producer.join(5)
        if reader.ident is not None:
            reader.join(5)
        for future in reversed(runtime.pool.futures):
            if not future.done():
                future.set_result(None)
        if receiver is not None:
            receiver.close()
            sender.close()

    assert snapshot_ready.is_set()
    assert len(snapshots[0].children) == 1
    assert snapshots[0].children[0].status is Status.QUEUED
    snapshots[0].children[0]._format()


def queue_work(scheduler, runtime, name, tag=None):
    node = Node(name, NodeType.TASK)
    receiver, sender = Pipe(duplex=False)
    proxy = ResultProxy(receiver)
    scheduler._queue(serialize_call(dummy, (), {}), node, None, sender, tag)
    return node, proxy


def test_unlimited_work_schedules_immediately():
    scheduler, runtime = make_scheduler()
    node, _ = queue_work(scheduler, runtime, "a")

    assert node.id in scheduler.futures
    assert scheduler.pending == []
    assert len(runtime.pool.calls) == 1


def test_submit_returns_handle_backed_by_result_proxy():
    scheduler, runtime = make_scheduler()
    node = Node("root", NodeType.FLOW)

    handle = scheduler.submit(dummy, node=node)

    assert isinstance(handle._proxy, ResultProxy)
    assert node.id in scheduler.futures

    scheduler.futures[node.id].set_result(42)
    assert handle.result() == 42


def test_tag_limit_keeps_extra_work_pending():
    scheduler, runtime = make_scheduler({"cpu": 1})
    first, _ = queue_work(scheduler, runtime, "first", "cpu")
    second, _ = queue_work(scheduler, runtime, "second", "cpu")

    assert first.id in scheduler.futures
    assert second.id not in scheduler.futures
    assert [work[1] for work in scheduler.pending] == [second]
    assert scheduler.running["cpu"] == 1


def test_pending_work_runs_when_tag_is_released():
    scheduler, runtime = make_scheduler({"cpu": 1})
    first, first_proxy = queue_work(scheduler, runtime, "first", "cpu")
    second, _ = queue_work(scheduler, runtime, "second", "cpu")

    runtime.pool.futures[0].set_result("done")

    assert first_proxy.result() == "done"
    assert first.status is Status.FINISHED
    assert second.id in scheduler.futures
    assert scheduler.pending == []
    assert scheduler.running["cpu"] == 1


@pytest.mark.parametrize("outcome", ["success", "failure", "cancelled"])
@pytest.mark.parametrize("count", [2, 300])
def test_already_completed_futures_drain_pending_work(monkeypatch, caplog, outcome, count):
    scheduler, runtime = make_scheduler({"cpu": 1})
    _, blocker_proxy = queue_work(scheduler, runtime, "blocker", "cpu")
    queued = [queue_work(scheduler, runtime, str(i), "cpu") for i in range(count)]

    def schedule_completed(fn, args=(), timeout=None):
        future = Future()
        runtime.pool.calls.append((fn, args, timeout))
        if outcome == "success":
            future.set_result(42)
        elif outcome == "failure":
            future.set_exception(ValueError("task failed"))
        else:
            future.cancel()
        return future

    monkeypatch.setattr(runtime.pool, "schedule", schedule_completed)
    runtime.pool.futures[0].set_result("released")

    assert not caplog.records, "Completion callbacks must not raise"
    assert scheduler.pending == []
    assert scheduler.futures == {}
    assert scheduler.running["cpu"] == 0
    assert [call[1][2] for call in runtime.pool.calls[1:]] == [node.id for node, _ in queued]
    assert blocker_proxy.result() == "released"
    for node, proxy in queued:
        assert proxy.done()
        if outcome == "success":
            assert node.status is Status.FINISHED
            assert proxy.result() == 42
        elif outcome == "failure":
            assert node.status is Status.FAILED
            with pytest.raises(ValueError, match="task failed"):
                proxy.result()
        else:
            assert node.status is Status.CANCELLED
            with pytest.raises(CancelledError):
                proxy.result()


def test_immediate_scheduling_failure_does_not_strand_pending_work(monkeypatch):
    scheduler, runtime = make_scheduler({"cpu": 1})
    queue_work(scheduler, runtime, "blocker", "cpu")
    failed, failed_proxy = queue_work(scheduler, runtime, "failed", "cpu")
    next_node, next_proxy = queue_work(scheduler, runtime, "next", "cpu")
    original_schedule = runtime.pool.schedule
    attempted = []

    def fail_first(fn, args=(), timeout=None):
        attempted.append(args[2])
        if len(attempted) == 1:
            raise RuntimeError("pool rejected submission")
        return original_schedule(fn, args=args, timeout=timeout)

    monkeypatch.setattr(runtime.pool, "schedule", fail_first)
    runtime.pool.futures[0].set_result(None)

    assert attempted == [failed.id, next_node.id]
    assert failed.status is Status.FAILED
    with pytest.raises(RuntimeError, match="pool rejected submission"):
        failed_proxy.result()
    assert next_node.id in scheduler.futures
    assert scheduler.pending == []
    assert scheduler.running["cpu"] == 1
    scheduler.futures[next_node.id].set_result(42)
    assert next_proxy.result() == 42
    assert scheduler.running["cpu"] == 0


def test_pending_cancellation_removes_work_without_consuming_tag():
    scheduler, runtime = make_scheduler({"cpu": 1})
    first, _ = queue_work(scheduler, runtime, "first", "cpu")
    second, second_proxy = queue_work(scheduler, runtime, "second", "cpu")

    scheduler._cancel(second)

    assert second_proxy.done()
    assert second.status is Status.CANCELLED
    assert second.finished is not None
    assert second.started is None
    assert second.id not in scheduler.futures
    assert all(work[1] is not second for work in scheduler.pending)
    assert scheduler.running["cpu"] == 1
    assert first.id in scheduler.futures

    with pytest.raises(CancelledError):
        second_proxy.result()


def test_pending_cancellation_records_finish_without_start():
    scheduler, runtime = make_scheduler({"cpu": 1})
    queue_work(scheduler, runtime, "blocker", "cpu")
    target, target_proxy = queue_work(scheduler, runtime, "target", "cpu")

    assert target.started is None
    assert target.finished is None

    scheduler._cancel(target)

    assert target.status is Status.CANCELLED
    assert target.started is None
    assert target.finished is not None

    with pytest.raises(CancelledError):
        target_proxy.result()


def test_cancelling_pending_work_allows_next_pending_item_to_advance():
    scheduler, runtime = make_scheduler({"cpu": 1})
    _, _ = queue_work(scheduler, runtime, "first", "cpu")
    second, _ = queue_work(scheduler, runtime, "second", "cpu")
    third, _ = queue_work(scheduler, runtime, "third", "cpu")

    scheduler._cancel(second)
    runtime.pool.futures[0].set_result("done")

    assert second.status is Status.CANCELLED
    assert third.id in scheduler.futures
    assert scheduler.pending == []


def test_running_cancellation_delegates_to_process_future():
    scheduler, runtime = make_scheduler()
    node, proxy = queue_work(scheduler, runtime, "a")
    future = scheduler.futures[node.id]

    scheduler._cancel(node)

    assert future.cancelled()
    assert proxy.done()
    assert node.status is Status.CANCELLED
    assert node.finished is not None


def test_cancellation_propagates_to_unfinished_descendants():
    scheduler, runtime = make_scheduler({"cpu": 1})
    parent = Node("parent", NodeType.TASK)
    runtime.nodes[parent.id] = parent
    parent.status = Status.RUNNING

    child1 = parent.add("child1", NodeType.TASK)
    child2 = parent.add("child2", NodeType.TASK)
    receiver1, sender1 = Pipe(duplex=False)
    receiver2, sender2 = Pipe(duplex=False)
    scheduler._queue(serialize_call(dummy, (), {}), child1, parent, sender1, "cpu")
    scheduler._queue(serialize_call(dummy, (), {}), child2, parent, sender2, "cpu")

    scheduler._cancel(parent)

    assert child1.status is Status.CANCELLED
    assert child2.status is Status.CANCELLED
    receiver1.close()
    receiver2.close()


def test_finished_node_cancellation_is_noop():
    scheduler, runtime = make_scheduler()
    node = Node("done", NodeType.TASK)
    node.status = Status.FINISHED
    runtime.nodes[node.id] = node

    scheduler._cancel(node)

    assert node.status is Status.FINISHED


def test_oldest_eligible_work_schedules_without_head_of_line_blocking():
    scheduler, runtime = make_scheduler({"blocked": 1, "free": 1})

    blocker, _ = queue_work(scheduler, runtime, "blocker", "blocked")
    blocked, _ = queue_work(scheduler, runtime, "blocked", "blocked")
    free, _ = queue_work(scheduler, runtime, "free", "free")

    assert blocker.id in scheduler.futures
    assert blocked.id not in scheduler.futures
    assert free.id in scheduler.futures
    assert [work[1] for work in scheduler.pending] == [blocked]


def test_completion_releases_tag_exactly_once():
    scheduler, runtime = make_scheduler({"cpu": 1})
    node, proxy = queue_work(scheduler, runtime, "a", "cpu")
    future = scheduler.futures[node.id]

    assert scheduler.running["cpu"] == 1
    future.set_result(1)

    assert proxy.result() == 1
    assert node.status is Status.FINISHED
    assert node.finished is not None
    assert scheduler.running["cpu"] == 0


def test_stop_is_idempotent():
    scheduler, runtime = make_scheduler()
    scheduler.thread = FakeThread()

    scheduler.stop()
    scheduler.stop()

    assert scheduler.requests.qsize() == 1
    assert scheduler.thread.joins == 1


def test_cancel_is_idempotent_for_pending_work():
    scheduler, runtime = make_scheduler({"cpu": 1})
    queue_work(scheduler, runtime, "blocker", "cpu")
    target, _ = queue_work(scheduler, runtime, "target", "cpu")

    scheduler._cancel(target)
    scheduler._cancel(target)

    assert target.status is Status.CANCELLED
    assert all(work[1] is not target for work in scheduler.pending)


def test_cancel_is_idempotent_for_running_work():
    scheduler, runtime = make_scheduler()
    node, _ = queue_work(scheduler, runtime, "a")

    scheduler._cancel(node)
    scheduler._cancel(node)

    assert node.status is Status.CANCELLED


def test_missing_worker_does_not_stop_message_processing(monkeypatch):
    scheduler, runtime = make_scheduler()
    node = Node("task", NodeType.TASK)
    node.status = Status.QUEUED
    runtime.nodes[node.id] = node

    def missing_worker(pid):
        raise NoSuchProcess(pid)

    monkeypatch.setattr("orcflow.scheduler.Worker", missing_worker)
    scheduler.requests.put((Status.RUNNING, node.id, 123))
    scheduler.requests.put((Request.PROGRESS, node.id, 0.5))
    scheduler.requests.put((Request.STOP,))

    scheduler._run()

    assert node.progress == 0.5
    assert runtime.registry == {}


@pytest.mark.parametrize("parent_status", [
    Status.CANCELLED, Status.FAILED, Status.FINISHED,
])
def test_late_child_of_ended_parent_is_cancelled(parent_status):
    scheduler, runtime = make_scheduler({"cpu": 1})
    parent = Node("parent", NodeType.TASK)
    parent.status = parent_status
    runtime.nodes[parent.id] = parent
    receiver, sender = Pipe(duplex=False)
    proxy = ResultProxy(receiver)
    try:
        scheduler.requests.put((
            Request.SUBMIT, serialize_call(dummy, (), {}), "child", parent.id,
            "child", "cpu", None, sender,
        ))
        scheduler.requests.put((Request.STOP,))
        scheduler._run()

        assert runtime.pool.calls == []
        assert scheduler.pending == []
        assert scheduler.running == {}
        child = runtime.nodes["child"]
        assert parent.children == [child]
        assert child.status is Status.CANCELLED
        assert child.started is None
        assert child.finished is not None
        assert proxy.done()
        with pytest.raises(CancelledError):
            proxy.result()
    finally:
        receiver.close()
        sender.close()


def test_direct_submission_under_cancelled_parent_is_cancelled():
    scheduler, runtime = make_scheduler()
    parent = Node("parent", NodeType.TASK)
    parent.status = Status.CANCELLED
    runtime.nodes[parent.id] = parent

    handle = scheduler.submit(dummy, parent=parent.id, name="child")

    assert runtime.pool.calls == []
    assert parent.children[0].status is Status.CANCELLED
    assert handle.done()
    with pytest.raises(CancelledError):
        handle.result()
