# After a successful build, keep a numbered copy: releases/final-1.N.pdf
use File::Copy;
use File::Compare;

$success_cmd = 'internal save_release %D';

sub save_release {
    my ($pdf) = @_;
    mkdir 'releases' unless -d 'releases';
    my $last = -1;
    for (glob 'releases/final-1.*.pdf') {
        $last = $1 if /final-1\.(\d+)\.pdf$/ && $1 > $last;
    }
    # Skip if the PDF has not changed since the newest copy.
    return 0 if $last >= 0 && compare($pdf, "releases/final-1.$last.pdf") == 0;
    my $next = $last + 1;
    copy($pdf, "releases/final-1.$next.pdf") or return 1;
    print "Saved releases/final-1.$next.pdf\n";
    return 0;
}
