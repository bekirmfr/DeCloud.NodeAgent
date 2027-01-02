namespace DeCloud.NodeAgent.Infrastructure.Services;

/// <summary>
/// The most that all VMs together may send or get, learned from what really goes through. When they
/// reach it, it goes up a step; if more gets through then, it stays there and the next step follows,
/// and if not, it goes back. It goes down when data waits in a queue at the provider, which slow
/// pings show (<see cref="PingWatch"/>). Called once a second for each direction.
/// </summary>
internal sealed class LearnedLimit(long limit)
{
    /// <summary>The VMs never come to a stop, whatever else is going on on this line.</summary>
    public const long Lowest = 1_000_000;

    /// <summary>For a line that was never measured: more than any has, so that only the VMs' own limits count.</summary>
    public const long Unknown = 10_000_000_000;

    private const double Largest = 0.2, Smallest = 0.05;
    /// <summary>Near where the line was full before. What is too much is not shared, and all VMs wait for it.</summary>
    private const double Careful = 0.075;
    /// <summary>A step has this many seconds to show that more gets through: a far connection takes a while to get faster.</summary>
    private const int Trial = 4;
    /// <summary>After going down, until the pings show what it did.</summary>
    private const int Settle = 6;
    /// <summary>Before it looks for more again; the double the next time.</summary>
    private const int Rest = 12, LongestRest = 60;

    private double _limit = limit, _step = Smallest;
    private double _before, _last;
    /// <summary>Where the line was full the last time, and how often in a row.</summary>
    private double _full;
    private int _times;
    private int _trying, _resting, _settling;

    public long Limit => (long)_limit;

    /// <summary>Without the step that it is only trying now.</summary>
    public long Proven => (long)(_trying > 0 ? _before : _limit);

    /// <summary>What a test showed to be possible. It may have been slower than the line, so it never lowers the limit.</summary>
    public void AtLeast(long speed)
    {
        if (speed <= _limit && _limit != Unknown) return;
        _limit = speed;
        Forget();
    }

    /// <summary>What it learned about when the line is full doesn't count any more.</summary>
    public void Forget() => (_full, _times, _step, _trying, _resting, _settling) = (0, 0, Smallest, 0, 0, 0);

    /// <param name="through">Bits that went through in the last second.</param>
    /// <param name="full">Pings are slow, and it is this direction that the VMs are filling.</param>
    /// <param name="queue">Pings take a little longer: something waits at the provider.</param>
    /// <returns>True when it went below what got through just now, so that a queue must get shorter.</returns>
    public bool Next(double through, bool full, bool queue)
    {
        var now = (through + _last) / 2; // one second alone jumps
        _last = through;

        if (_settling > 0) _settling--;
        if (_resting > 0) _resting--;
        if (full && _settling == 0)
        {
            _settling = Settle;
            // Half at most: one reading may be wrong, and after the next it can go on.
            var followed = now * 0.9 > _limit / 2;
            _limit = Math.Max(Lowest, Math.Max(now * 0.9, _limit / 2));
            IsFullAt(now);
            return followed || _limit == Lowest;
        }

        if (_trying > 0)
        {
            if (now >= (_before + _limit) / 2)
            {
                _trying = 0;
                var faster = _limit > _full * 1.1; // than when it was full
                _step = Math.Min(_step * 1.5, faster ? Largest : Careful);
                if (faster) _times = 0;
            }
            else if (now < _before * 0.9)
            {
                // The VMs want less than before. That says nothing about the line.
                (_limit, _trying) = (_before, 0);
            }
            else if (--_trying == 0)
            {
                // No more gets through. With a queue at the provider: a bit below that, so that the queue
                // is here, where it can be shared. Without one it may be all that the VMs' plans allow.
                _limit = queue ? Math.Clamp(now * 0.95, Lowest, _before) : _before;
                IsFullAt(now);
                return false;
            }
        }
        if (_trying == 0 && _resting == 0 && !full && now >= _limit * 0.95)
            (_before, _limit, _trying) = (_limit, _limit * (1 + _step), Trial);
        return false;
    }

    /// <summary>It looks for more again later, each time later: it costs everybody a moment of a full line.</summary>
    private void IsFullAt(double speed)
    {
        (_full, _step, _trying) = (speed, Smallest, 0);
        _resting = Math.Min(Rest << Math.Min(_times++, 4), LongestRest);
    }
}

/// <summary>Whether pings take clearly longer than usual on this line, near or far.</summary>
internal sealed class PingWatch(double? usual = null)
{
    private const int Few = 5;
    private readonly Queue<double> _recent = new();
    private double? _usual = usual;

    public double? Usual => _usual;

    /// <summary>False without any answer lately: then nobody can tell whether the line is full.</summary>
    public bool Knows => _recent.Any(double.IsFinite);

    /// <summary>All of the last few but one. In a full line every ping waits; on a phone network one or two are often slow.</summary>
    public bool Slow => Knows && _recent.Count == Few && _recent.Order().ElementAt(1) > _usual + Math.Max(50, _usual!.Value / 2);

    /// <summary>They got much faster lately: what waits gets less, and there is nothing more to do.</summary>
    public bool Recovers => _recent.Count == Few && _recent.Last() < _recent.First() / 2;

    /// <summary>Most of the last few took a little longer. Too little to call the line full by itself.</summary>
    public bool Raised => Knows && _recent.Count == Few && _recent.Order().ElementAt(Few / 2) > _usual + Math.Max(5, _usual!.Value / 20);

    /// <param name="milliseconds">Null: no answer.</param>
    /// <param name="quiet">The VMs use little of the line, so this is how long it takes by itself.</param>
    public void Add(double? milliseconds, bool quiet)
    {
        if (_recent.Count == Few) _recent.Dequeue();
        _recent.Enqueue(milliseconds ?? double.PositiveInfinity);
        if (milliseconds is not { } ms) return;
        if (_usual is null || ms < _usual) _usual = ms;
        else if (quiet) _usual += (ms - _usual) * 0.01;
    }

    /// <summary>The VMs can't be the reason: another line, or other programs on it.</summary>
    public void TakeAsUsual()
    {
        if (Knows) _usual = _recent.Where(double.IsFinite).Order().First();
        _recent.Clear();
    }
}

/// <summary>Both directions of the line. Pings tell that it is full, not in which direction.</summary>
/// <param name="usualPing">From before a restart: on a line that is full at the start, slow pings would look usual.</param>
internal sealed class LineLearner(long down, long up, double? usualPing = null)
{
    /// <summary>So many times down without a shorter queue: it isn't the VMs' queue.</summary>
    private const int Useless = 3;

    private readonly PingWatch _pings = new(usualPing);
    private int _lowered;

    public LearnedLimit Down { get; } = new(down);
    public LearnedLimit Up { get; } = new(up);
    public double? UsualPing => _pings.Usual;

    /// <summary>Once a second.</summary>
    /// <param name="down">Bits that the VMs got in it, and <paramref name="up"/> that they sent.</param>
    /// <param name="ping">In milliseconds; null without an answer.</param>
    public void Next(double down, double up, double? ping)
    {
        double downUse = down / Down.Limit, upUse = up / Up.Limit, most = Math.Max(downUse, upUse);
        _pings.Add(ping, quiet: most < 0.3);
        // Without pings a full line can't be told from a slow one: everything stays as it is.
        if (!_pings.Knows) return;

        if (!_pings.Slow) _lowered = 0;
        else if (_lowered >= Useless)
        {
            _pings.TakeAsUsual();
            Down.Forget();
            Up.Forget();
            _lowered = 0;
        }
        var slow = _pings.Slow && !_pings.Recovers;
        var downFollowed = Down.Next(down, slow && Fills(down, downUse), _pings.Raised);
        var upFollowed = Up.Next(up, slow && Fills(up, upUse), _pings.Raised);
        if (downFollowed || upFollowed) _lowered++;

        // The one that is used more, or both. Who sends hardly anything doesn't fill a line.
        bool Fills(double through, double use) => through > LearnedLimit.Lowest / 2 && use > most / 2;
    }
}
