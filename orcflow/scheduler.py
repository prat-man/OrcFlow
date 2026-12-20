from functools import partial
import time
from threading import RLock, Thread

from multiprocessing import Pipe

from psutil import NoSuchProcess

from orcflow import utils
from orcflow.node import NodeType
from orcflow.types import Request, Status
from orcflow.handle import Handle, ResultProxy
from orcflow.serialization import serialize_call
from orcflow.worker import Client, Worker, execute


class Scheduler:
    """Accept work, schedule it, and track its execution state."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.requests = runtime.manager.Queue()
        self.futures = {}
        self.pending = []
        self.running = {}
        self.client = Client(runtime.id, runtime.verbose, self.requests)
        self.lock = RLock()
        self._stopped = False
        self._scheduling = False

        # Worker requests are handled without blocking the main thread.
        self.thread = Thread(target=self._run, daemon=True)

    def start(self):
        """Start listening for worker requests."""
        self.thread.start()

    def stop(self):
        """Stop the scheduler thread cleanly."""
        with self.lock:
            if self._stopped:
                return
            self._stopped = True

        self.requests.put((Request.STOP,))
        self.thread.join()

    def wait_idle(self):
        """Block until all scheduled and queued work has settled."""
        while True:
            with self.lock:
                if not self.futures and not self.pending:
                    return

            time.sleep(0.01)

    def submit(self, fn, args=(), kwargs=None, *, node=None, parent=None, name=None, tag=None, timeout=None):
        """Accept a flow or task for execution."""
        # Serialize the callable and arguments before crossing the process boundary.
        payload = serialize_call(fn, args, {} if kwargs is None else kwargs)

        # Every submission receives its result through the same reply channel.
        receiver, sender = Pipe(duplex=False)

        with self.lock:
            parent = self.runtime.nodes[parent] if parent is not None else None
            if node is None:
                node = parent.add(name, NodeType.TASK)
            self._queue(payload, node, parent, sender, tag, timeout)
        
        return Handle(ResultProxy(receiver), lambda: self._cancel(node))

    def _queue(self, payload, node, parent, reply, tag=None, timeout=None):
        """Queue work until its concurrency limit allows it to run."""
        with self.lock:
            self.runtime.nodes[node.id] = node
            node.status = Status.QUEUED

            if self.runtime.verbose:
                utils.log(Status.QUEUED, node.name, self.runtime)

            work = payload, node, reply, tag, timeout
            self.pending.append(work)

            if parent is not None and parent.status in {
                Status.CANCELLED,
                Status.FAILED,
                Status.FINISHED,
            }:
                self._cancel(node)
            else:
                self._schedule_pending()

    def _can_schedule(self, tag):
        """Return whether a tag currently has capacity."""
        if tag is None or tag not in self.runtime.concurrency:
            return True

        return self.running.get(tag, 0) < self.runtime.concurrency[tag]

    def _schedule(self, payload, node, reply, tag=None, timeout=None):
        """Put queued work onto the process pool."""
        if tag in self.runtime.concurrency:
            self.running[tag] = self.running.get(tag, 0) + 1

        try:
            future = self.runtime.pool.schedule(
                execute,
                args=(payload, self.client, node.id, node.name),
                timeout=timeout)
        except Exception as exc:
            node.status = Status.FAILED
            node.finished = time.perf_counter()
            self._release(tag)

            try:
                reply.send((Status.FAILED, exc))
            except (BrokenPipeError, EOFError, OSError):
                pass
            finally:
                reply.close()

            return

        self.futures[node.id] = future

        # The scheduler owns the real process future; callers only see replies.
        future.add_done_callback(partial(self._complete, node.id, tag, reply))

    def _complete(self, node_id, tag, reply, future):
        """Record completion and release the task's concurrency slot."""
        with self.lock:
            self.futures.pop(node_id, None)
            node = self.runtime.nodes[node_id]
            node.finished = time.perf_counter()

            for pid, worker in self.runtime.registry.items():
                if worker.node is node:
                    del self.runtime.registry[pid]
                    break

            try:
                if future.cancelled():
                    node.status = Status.CANCELLED

                    try:
                        reply.send((Status.CANCELLED, None))
                    except (BrokenPipeError, EOFError, OSError):
                        pass

                    return

                exc = future.exception()

                if exc is None:
                    value = future.result()
                    node.status = Status.FINISHED

                    try:
                        reply.send((Status.FINISHED, value))
                    except (BrokenPipeError, EOFError, OSError):
                        pass

                else:
                    node.status = Status.FAILED

                    try:
                        reply.send((Status.FAILED, exc))
                    except (BrokenPipeError, EOFError, OSError):
                        pass
                    except Exception:
                        try:
                            reply.send((Status.FAILED, RuntimeError(str(exc))))
                        except (BrokenPipeError, EOFError, OSError):
                            pass

            finally:
                self._cancel_children(node)
                reply.close()
                self._release(tag)
                self._schedule_pending()

    def _cancel(self, node):
        """Cancel a node and its unfinished descendants."""
        with self.lock:
            if node.status in {
                Status.FINISHED,
                Status.FAILED,
                Status.CANCELLED,
            }:
                return

            self._cancel_children(node)

            for work in list(self.pending):
                if work[1] is node:
                    self.pending.remove(work)

                    _, _, reply, _, _ = work

                    node.status = Status.CANCELLED
                    node.finished = time.perf_counter()

                    try:
                        reply.send((Status.CANCELLED, None))
                    except (BrokenPipeError, EOFError, OSError):
                        pass
                    finally:
                        reply.close()

                    return

            future = self.futures.get(node.id)

            if future is not None:
                future.cancel()

    def _cancel_children(self, node):
        """Cancel all unfinished children."""
        for child in node.children:
            if child.status not in {
                Status.FINISHED,
                Status.FAILED,
                Status.CANCELLED,
            }:
                self._cancel(child)

    def _release(self, tag):
        """Release one running slot for a limited tag."""
        if tag in self.runtime.concurrency:
            self.running[tag] -= 1

    def _schedule_pending(self):
        """Schedule queued work whose tag now has capacity."""
        # An already completed future can call back into this method immediately.
        if self._scheduling:
            return

        self._scheduling = True
        try:
            while True:
                work = next(
                    (work for work in self.pending if self._can_schedule(work[3])),
                    None,
                )
                if work is None:
                    return

                self.pending.remove(work)
                self._schedule(*work)
        finally:
            self._scheduling = False

    def _run(self):
        """Handle messages sent back by worker processes."""
        while True:
            # Block here until a worker or shutdown sends a message.
            message = self.requests.get()
            kind = message[0]

            if kind == Request.STOP:
                return

            if kind is Status.RUNNING:
                _, node_id, pid = message

                with self.lock:
                    node = self.runtime.nodes[node_id]
                    try:
                        worker = self.runtime.registry.setdefault(pid, Worker(pid))
                    except NoSuchProcess:
                        # The worker may exit before its start message is handled.
                        continue

                    if node.status is Status.QUEUED:
                        node.status = Status.RUNNING
                        node.started = time.perf_counter()
                        worker.node = node

            elif kind == Request.SUBMIT:
                _, payload, node_id, parent_id, name, tag, timeout, reply = message

                # The real tree lives in the parent process.
                with self.lock:
                    parent = self.runtime.nodes[parent_id]
                    node = parent.add(name, NodeType.TASK, node_id)
                    self._queue(payload, node, parent, reply, tag, timeout)

            elif kind == Request.CANCEL:
                _, node_id = message
                node = self.runtime.nodes[node_id]
                self._cancel(node)

            elif kind == Request.PROGRESS:
                _, node_id, value = message
                self.runtime.nodes[node_id].progress = value
